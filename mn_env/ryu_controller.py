# mn_env/ryu_controller.py
"""
DQN Routing Controller — Ryu OpenFlow 1.3.

PHASE C FIX: Sửa bug port mapping cho congestion hosts.

BUG GỐC:
  _get_host_port() trả về min(host_ports) → khi switch E1 có 2 hosts
  (h_src trên port 1, h_cg1 trên port 4), congestion flow luôn 
  output về port 1 (h_src) thay vì port 4 (h_cg1).
  → iperf traffic không đi qua mạng → utilization = 0%.

FIX:
  1. Thêm host_port_map: ánh xạ (switch_dpid, host_name) → port_no
  2. Sửa _resolve_port(): khi neighbor là host, lookup host_port_map
  3. Sửa install_congestion_flow(): truyền host name vào _resolve_port()
  4. Discover host ports qua LLDP hoặc port numbering convention

Chạy:
    ryu-manager mn_env/ryu_controller.py --observe-links
"""

import json, time, os, sys, threading

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (
    CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
)
from ryu.ofproto import ofproto_v1_3, ether
from ryu.lib.packet import packet, ethernet, arp
from ryu.app.wsgi import WSGIApplication, ControllerBase, route
from ryu.topology import event as topo_event
from webob import Response

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mn_env.config import (
    DPID_TO_NAME, SWITCH_DPID, HOST_IP, HOST_MAC,
    MIN_LINKS_KNOWN, CG_HOSTS
)

STATS_POLL_INTERVAL = 1

LINK_BANDWIDTH_MBPS = {
    ('SRC', 'E1'): 8.0, ('E1', 'SRC'): 8.0,
    ('SRC', 'E2'): 8.0, ('E2', 'SRC'): 8.0,
    ('SRC', 'E3'): 8.0, ('E3', 'SRC'): 8.0,
    ('E1',  'C1'): 6.0, ('C1',  'E1'): 6.0,
    ('E1',  'C2'): 6.0, ('C2',  'E1'): 6.0,
    ('E2',  'C1'): 6.0, ('C1',  'E2'): 6.0,
    ('E2',  'C2'): 6.0, ('C2',  'E2'): 6.0,
    ('E2',  'C3'): 6.0, ('C3',  'E2'): 6.0,
    ('E3',  'C3'): 6.0, ('C3',  'E3'): 6.0,
    ('E3',  'C4'): 6.0, ('C4',  'E3'): 6.0,
    ('C1',  'C2'): 4.0, ('C2',  'C1'): 4.0,
    ('C2',  'C3'): 4.0, ('C3',  'C2'): 4.0,
    ('C3',  'C4'): 4.0, ('C4',  'C3'): 4.0,
    ('C1',  'C3'): 4.0, ('C3',  'C1'): 4.0,
    ('C2',  'C4'): 4.0, ('C4',  'C2'): 4.0,
    ('C1',  'A1'): 6.0, ('A1',  'C1'): 6.0,
    ('C2',  'A1'): 6.0, ('A1',  'C2'): 6.0,
    ('C2',  'A2'): 6.0, ('A2',  'C2'): 6.0,
    ('C3',  'A2'): 6.0, ('A2',  'C3'): 6.0,
    ('C3',  'A3'): 6.0, ('A3',  'C3'): 6.0,
    ('C4',  'A3'): 6.0, ('A3',  'C4'): 6.0,
    ('A1', 'DST'): 8.0, ('DST',  'A1'): 8.0,
    ('A2', 'DST'): 8.0, ('DST',  'A2'): 8.0,
    ('A3', 'DST'): 8.0, ('DST',  'A3'): 8.0,
}

SRC_IP  = HOST_IP['SRC']
DST_IP  = HOST_IP['DST']
SRC_MAC = HOST_MAC['SRC']
DST_MAC = HOST_MAC['DST']

# Priority constants
PRIORITY_DQN_ICMP    = 220
PRIORITY_OSPF_ICMP   = 210
PRIORITY_BG_IPERF    = 100
PRIORITY_CONGESTION  = 90
PRIORITY_ARP_TO_CTRL = 50
PRIORITY_TABLE_MISS  = 0

# Proxy ARP table
IP_TO_MAC = {
    SRC_IP: SRC_MAC,
    DST_IP: DST_MAC,
}
for _name, _info in CG_HOSTS.items():
    IP_TO_MAC[_info['ip']] = _info['mac']

# ══════════════════════════════════════════════════════════════
# FIX: Host-to-switch port mapping
# ══════════════════════════════════════════════════════════════
# 
# Vấn đề: Mininet tạo links theo thứ tự trong FatTreeTopo.build().
# Port numbering trên mỗi switch:
#   - Port 1, 2, 3... cho topology links (theo thứ tự addLink)
#   - Host ports = ports KHÔNG dùng cho switch-switch links
#
# Với E1 (dpid=1):
#   Port 1: SRC→E1 (topology link đầu tiên qua E1)
#   Port 2: E1→C1
#   Port 3: E1→C2
#   Port 4: h_cg1→E1 (congestion host, addLink cuối cùng)
#
# Với A3 (dpid=10):
#   Port 1: C3→A3
#   Port 2: C4→A3
#   Port 3: A3→DST
#   Port 4: h_cg3→A3
#
# _get_host_port() cũ: trả về min(host_ports)
#   E1: min({1, 4}) = 1 = SRC port → SAI cho h_cg1!
#   A3: min({3, 4}) = 3 = DST port → SAI cho h_cg3!
#
# FIX: Dùng MAC address learning từ packet-in để biết host nào
# trên port nào. Hoặc đơn giản hơn: host ports = sorted by number,
# port nhỏ nhất = main host (SRC/DST), port lớn nhất = congestion host.

# Map: host_name → (switch_name, expected_position)
# Position: 'first' = main host (port nhỏ nhất), 'last' = congestion host (port lớn nhất)
_HOST_PORT_POSITION = {
    'SRC':    ('E1', 'first'),    # SRC nối E1 đầu tiên
    'DST':    ('A1', 'first'),    # DST nối A1 đầu tiên (nhưng cũng A2, A3)
    'h_cg1':  ('E1', 'last'),     # h_cg1 nối E1 cuối cùng
    'h_cg2':  ('E2', 'last'),     # h_cg2 nối E2 cuối cùng  
    'h_cg3':  ('A3', 'last'),     # h_cg3 nối A3 cuối cùng
}


class DQNController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.port_map  = {}
        
        # FIX: host port map - populated by MAC learning
        # Key: (dpid, mac_address) → port_no
        self.mac_to_port = {}
        # Key: (dpid, host_name) → port_no
        self.host_port_map = {}
        
        kwargs['wsgi'].register(DQNRestAPI, {'controller': self})

        self.port_prev_stats = {}
        self.link_metrics    = {}
        self._metrics_lock   = threading.Lock()

        self._poll_running = True
        self._poll_thread  = threading.Thread(
            target=self._port_stats_polling_loop,
            daemon=True, name='port-stats-poller'
        )
        self._poll_thread.start()

        # ── Echo-based delay measurement (MỚI) ──
        self.echo_rtts = {}           # {dpid: rtt_seconds}
        self._echo_send_times = {}    # {dpid: send_timestamp}
        self.measured_link_delays = {} # {(src_name, dst_name): delay_ms}
 
        # Thread gửi echo probes định kỳ
        self._echo_thread = threading.Thread(
            target=self._echo_probe_loop,
            daemon=True, name='echo-prober'
        )
        self._echo_thread.start()
        self.logger.info('[DQNController] Echo delay prober started')


    # ── OpenFlow handlers ────────────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp      = ev.msg.datapath
        ofproto = dp.ofproto
        parser  = dp.ofproto_parser
        dpid    = dp.id

        self.datapaths[dpid] = dp
        if dpid not in self.port_map:
            self.port_map[dpid] = {}

        sw_name = DPID_TO_NAME.get(dpid, f'dpid_{dpid}')
        self.logger.info(f'[Switch] Connected: {sw_name} (dpid={dpid})')

        self._add_flow(dp, PRIORITY_TABLE_MISS, parser.OFPMatch(), [])
        self._add_flow(dp, 100,
            parser.OFPMatch(eth_type=ether.ETH_TYPE_LLDP),
            [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                    ofproto.OFPCML_NO_BUFFER)]
        )
        self._install_arp_to_controller(dp)

    @set_ev_cls(topo_event.EventLinkAdd)
    def link_add_handler(self, ev):
        src = ev.link.src
        dst = ev.link.dst
        if src.dpid not in self.port_map:
            self.port_map[src.dpid] = {}
        self.port_map[src.dpid][dst.dpid] = src.port_no

        total = sum(len(v) for v in self.port_map.values())
        src_name = DPID_TO_NAME.get(src.dpid, f'dpid_{src.dpid}')
        dst_name = DPID_TO_NAME.get(dst.dpid, f'dpid_{dst.dpid}')
        self.logger.info(
            f'[LLDP] {src_name}:port{src.port_no} → {dst_name} '
            f'[links={total}/{MIN_LINKS_KNOWN}]'
        )

    # ── Proxy ARP + MAC Learning ─────────────────────────────────

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg     = ev.msg
        dp      = msg.datapath
        ofproto = dp.ofproto
        parser  = dp.ofproto_parser
        in_port = msg.match['in_port']
        dpid    = dp.id

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None:
            return
        
        # ══ FIX: MAC learning cho host port discovery ══
        # Khi host gửi ARP request, ta biết MAC → port mapping
        src_mac = eth.src
        self.mac_to_port[(dpid, src_mac)] = in_port
        
        # Map MAC → host name
        mac_to_host = {v: k for k, v in HOST_MAC.items()}
        for hname, hinfo in CG_HOSTS.items():
            mac_to_host[hinfo['mac']] = hname
        
        if src_mac in mac_to_host:
            host_name = mac_to_host[src_mac]
            sw_name = DPID_TO_NAME.get(dpid, str(dpid))
            old_port = self.host_port_map.get((dpid, host_name))
            self.host_port_map[(dpid, host_name)] = in_port
            if old_port != in_port:
                self.logger.info(
                    f'[MAC Learn] {host_name} (MAC={src_mac}) → '
                    f'{sw_name}:port{in_port}'
                )

        # ARP handling
        if eth.ethertype != 0x0806:
            return

        arp_pkt = pkt.get_protocol(arp.arp)
        if arp_pkt is None or arp_pkt.opcode != arp.ARP_REQUEST:
            return

        target_mac = IP_TO_MAC.get(arp_pkt.dst_ip)
        if target_mac is None:
            return

        reply_pkt = packet.Packet()
        reply_pkt.add_protocol(ethernet.ethernet(
            ethertype=0x0806, dst=arp_pkt.src_mac, src=target_mac,
        ))
        reply_pkt.add_protocol(arp.arp(
            opcode=arp.ARP_REPLY,
            src_mac=target_mac, src_ip=arp_pkt.dst_ip,
            dst_mac=arp_pkt.src_mac, dst_ip=arp_pkt.src_ip,
        ))
        reply_pkt.serialize()

        actions = [parser.OFPActionOutput(in_port)]
        dp.send_msg(parser.OFPPacketOut(
            datapath=dp, buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER, actions=actions,
            data=reply_pkt.data,
        ))

    # ── Flow management ──────────────────────────────────────────

    def install_path(self, path_nodes: list,
                     icmp_priority: int = PRIORITY_DQN_ICMP) -> dict:
        """Cài ICMP flow rules cho DQN/OSPF path."""
        if len(path_nodes) < 2:
            return {'success': False, 'errors': ['path too short'], 'rules': []}

        switches_in_path = [n for n in path_nodes if n in SWITCH_DPID]
        deadline = time.time() + 4.0
        while time.time() < deadline:
            missing = [n for n in switches_in_path
                       if not self.port_map.get(SWITCH_DPID[n])]
            if not missing:
                break
            time.sleep(0.3)

        switches = [n for n in path_nodes if n in SWITCH_DPID]
        errors, rules = [], []

        for sw_name in switches:
            dpid = SWITCH_DPID[sw_name]
            dp   = self.datapaths.get(dpid)
            if dp is None:
                errors.append(f'{sw_name}: no datapath')
                continue

            idx = path_nodes.index(sw_name)
            next_name = path_nodes[idx + 1]
            prev_name = path_nodes[idx - 1]

            fwd_port = self._resolve_port(dpid, sw_name, next_name)
            rev_port = self._resolve_port(dpid, sw_name, prev_name)

            if fwd_port is not None:
                self._install_icmp_flow(dp, SRC_IP, DST_IP, fwd_port, icmp_priority)
                self._install_tcp_flow(dp, SRC_IP, DST_IP, fwd_port, icmp_priority)
                rules.append(f'{sw_name} fwd→{next_name} port={fwd_port} p={icmp_priority}')
            else:
                errors.append(f'{sw_name}→{next_name}: port not found')

            if rev_port is not None:
                self._install_icmp_flow(dp, DST_IP, SRC_IP, rev_port, icmp_priority)
                self._install_tcp_flow(dp, DST_IP, SRC_IP, rev_port, icmp_priority)
                rules.append(f'{sw_name} rev→{prev_name} port={rev_port} p={icmp_priority}')
            else:
                errors.append(f'{sw_name}→{prev_name}: port not found')

        success = len(errors) == 0 and len(rules) >= len(switches) * 2

        for sw_name in switches:
            dpid = SWITCH_DPID[sw_name]
            dp = self.datapaths.get(dpid)
            if dp:
                self._install_arp_to_controller(dp)

        return {'success': success, 'errors': errors, 'rules': rules}

    # ═══════════════════════════════════════════════════════════
    # Congestion flow management — FIX port resolution
    # ═══════════════════════════════════════════════════════════

    def install_congestion_flow(self, path_nodes: list,
                                 src_ip: str, dst_ip: str,
                                 udp_port: int,
                                 priority: int = PRIORITY_CONGESTION) -> dict:
        """
        Install UDP flow rules cho congestion traffic.
        
        FIX: Dùng _resolve_port_for_host() cho congestion hosts
        thay vì _get_host_port() generic.
        """
        if len(path_nodes) < 2:
            return {'success': False, 'errors': ['path too short'], 'rules': []}

        switches = [n for n in path_nodes if n in SWITCH_DPID]
        errors, rules = [], []

        for sw_name in switches:
            dpid = SWITCH_DPID[sw_name]
            dp   = self.datapaths.get(dpid)
            if dp is None:
                errors.append(f'{sw_name}: no datapath')
                continue

            idx = path_nodes.index(sw_name)
            next_name = path_nodes[idx + 1]
            prev_name = path_nodes[idx - 1]

            # FIX: Dùng _resolve_port() đã sửa — phân biệt host nào
            fwd_port = self._resolve_port(dpid, sw_name, next_name)
            rev_port = self._resolve_port(dpid, sw_name, prev_name)

            if fwd_port is not None:
                self._install_udp_flow(dp, src_ip, dst_ip, udp_port,
                                       fwd_port, priority)
                rules.append(f'{sw_name} cg_fwd→{next_name} port={fwd_port}')
            else:
                errors.append(f'{sw_name}→{next_name}: port not found')

            if rev_port is not None:
                self._install_udp_flow(dp, dst_ip, src_ip, udp_port,
                                       rev_port, priority)
                rules.append(f'{sw_name} cg_rev→{prev_name} port={rev_port}')
            else:
                errors.append(f'{sw_name}→{prev_name}: port not found')

        success = len(errors) == 0
        if success:
            self.logger.info(
                f'[install_cg] OK: {src_ip}→{dst_ip} port={udp_port} '
                f'via {" → ".join(path_nodes)}'
            )
        else:
            self.logger.info(
                f'[install_cg] ERRORS: {errors}'
            )
        return {'success': success, 'errors': errors, 'rules': rules}

    def clear_congestion_flows(self) -> bool:
        for dpid, dp in list(self.datapaths.items()):
            ofproto = dp.ofproto
            parser  = dp.ofproto_parser
            match = parser.OFPMatch(
                eth_type=0x0800,
                ip_proto=17,
            )
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp,
                command=ofproto.OFPFC_DELETE,
                priority=PRIORITY_CONGESTION,
                match=match,
                out_port=ofproto.OFPP_ANY,
                out_group=ofproto.OFPG_ANY,
            ))
        time.sleep(0.3)
        return True

    # ── clear/install helpers ────────────────────────────────────

    def clear_icmp_flows(self) -> bool:
        for dpid, dp in list(self.datapaths.items()):
            ofproto = dp.ofproto
            parser  = dp.ofproto_parser
            # Xóa ICMP flows
            match_icmp = parser.OFPMatch(eth_type=0x0800, ip_proto=1)
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofproto.OFPFC_DELETE,
                match=match_icmp, out_port=ofproto.OFPP_ANY,
                out_group=ofproto.OFPG_ANY,
            ))
            # Xóa TCP flows (measurement)
            match_tcp = parser.OFPMatch(eth_type=0x0800, ip_proto=6)
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofproto.OFPFC_DELETE,
                match=match_tcp, out_port=ofproto.OFPP_ANY,
                out_group=ofproto.OFPG_ANY,
            ))
        time.sleep(0.5)
        return True

    def clear_all_flows(self) -> bool:
        for dpid, dp in list(self.datapaths.items()):
            ofproto = dp.ofproto
            parser  = dp.ofproto_parser
            dp.send_msg(parser.OFPFlowMod(
                datapath=dp, command=ofproto.OFPFC_DELETE,
                out_port=ofproto.OFPP_ANY, out_group=ofproto.OFPG_ANY,
                match=parser.OFPMatch(),
            ))
        time.sleep(0.5)
        for dpid, dp in list(self.datapaths.items()):
            ofproto = dp.ofproto
            parser  = dp.ofproto_parser
            self._add_flow(dp, PRIORITY_TABLE_MISS, parser.OFPMatch(), [])
            self._add_flow(dp, 100,
                parser.OFPMatch(eth_type=ether.ETH_TYPE_LLDP),
                [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                        ofproto.OFPCML_NO_BUFFER)])
            self._install_arp_to_controller(dp)
        time.sleep(0.3)
        return True

    def install_background_path(self, path_nodes: list,
                                udp_dst_port: int = 5001) -> dict:
        if len(path_nodes) < 2:
            return {'success': False, 'errors': ['path too short']}
        switches = [n for n in path_nodes if n in SWITCH_DPID]
        errors, rules = [], []
        for sw_name in switches:
            dpid = SWITCH_DPID[sw_name]
            dp   = self.datapaths.get(dpid)
            if dp is None:
                errors.append(f'{sw_name}: no datapath')
                continue
            idx = path_nodes.index(sw_name)
            next_name = path_nodes[idx + 1]
            prev_name = path_nodes[idx - 1]
            fwd_port = self._resolve_port(dpid, sw_name, next_name)
            rev_port = self._resolve_port(dpid, sw_name, prev_name)
            if fwd_port:
                self._install_udp_flow(dp, SRC_IP, DST_IP, udp_dst_port,
                                       fwd_port, PRIORITY_BG_IPERF)
                rules.append(f'{sw_name} bg_fwd→{next_name}')
            if rev_port:
                self._install_udp_flow(dp, DST_IP, SRC_IP, udp_dst_port,
                                       rev_port, PRIORITY_BG_IPERF)
                rules.append(f'{sw_name} bg_rev→{prev_name}')
        success = len(errors) == 0
        return {'success': success, 'errors': errors, 'rules': rules}

    # ══════════════════════════════════════════════════════════
    # FIX: Port resolution — phân biệt host nào trên port nào
    # ══════════════════════════════════════════════════════════

    def _resolve_port(self, curr_dpid, curr_name, neighbor_name):
        """
        Tìm output port trên switch curr_dpid để gửi tới neighbor_name.
        
        FIX: Phân biệt giữa multiple hosts trên cùng switch.
        """
        # Case 1: Neighbor là switch → dùng LLDP port_map
        if neighbor_name in SWITCH_DPID:
            nb_dpid = SWITCH_DPID[neighbor_name]
            return self.port_map.get(curr_dpid, {}).get(nb_dpid)
        
        # Case 2: Neighbor là host → phân biệt host nào
        return self._get_host_port_for(curr_dpid, curr_name, neighbor_name)

    def _get_host_port_for(self, dpid, sw_name, host_name):
        """
        FIX: Tìm port cho MỘT host cụ thể trên switch.
        
        Thứ tự ưu tiên:
        1. MAC learning (chính xác nhất — từ ARP packet-in)
        2. Position-based (first/last host port)
        3. Fallback: min(host_ports) (behavior cũ)
        
        Tại sao cần MAC learning?
        Port numbering trong Mininet phụ thuộc vào thứ tự addLink()
        trong topology_mininet.py. Nếu ai đó thay đổi thứ tự,
        position-based sẽ sai. MAC learning luôn đúng vì dựa trên
        packet thực tế từ host.
        """
        dp = self.datapaths.get(dpid)
        if dp is None:
            return None
        
        # Method 1: MAC learning — chính xác nhất
        # Tìm MAC address của host_name
        host_mac = None
        if host_name in HOST_MAC:
            host_mac = HOST_MAC[host_name]
        else:
            for hname, hinfo in CG_HOSTS.items():
                if hname == host_name:
                    host_mac = hinfo['mac']
                    break
        
        if host_mac and (dpid, host_mac) in self.mac_to_port:
            port = self.mac_to_port[(dpid, host_mac)]
            return port
        
        # Method 2: host_port_map (populated from packet-in)
        if (dpid, host_name) in self.host_port_map:
            return self.host_port_map[(dpid, host_name)]
        
        # Method 3: Position-based fallback
        ofproto = dp.ofproto
        switch_ports = set(self.port_map.get(dpid, {}).values())
        all_ports = {p for p in dp.ports if p != ofproto.OFPP_LOCAL}
        host_ports = sorted(all_ports - switch_ports)
        
        if not host_ports:
            return None
        
        # Kiểm tra position: 'first' hay 'last'
        position_info = _HOST_PORT_POSITION.get(host_name)
        if position_info:
            expected_sw, position = position_info
            expected_dpid = SWITCH_DPID.get(expected_sw)
            if expected_dpid == dpid:
                if position == 'first' and len(host_ports) >= 1:
                    self.logger.info(
                        f'[PortResolve] {host_name} → {sw_name}:port{host_ports[0]} (first)'
                    )
                    return host_ports[0]
                elif position == 'last' and len(host_ports) >= 2:
                    self.logger.info(
                        f'[PortResolve] {host_name} → {sw_name}:port{host_ports[-1]} (last)'
                    )
                    return host_ports[-1]
        
        # Method 4: Fallback — min (behavior cũ, cho SRC/DST trên switch chỉ có 1 host)
        self.logger.info(
            f'[PortResolve] {host_name} → {sw_name}:port{host_ports[0]} (fallback)'
        )
        return host_ports[0]

    def _install_icmp_flow(self, dp, src_ip, dst_ip, out_port, priority):
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        match = parser.OFPMatch(
            eth_type=0x0800, ip_proto=1,
            ipv4_src=src_ip, ipv4_dst=dst_ip,
        )
        actions = [parser.OFPActionOutput(out_port)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, command=ofproto.OFPFC_ADD,
            priority=priority, match=match, instructions=inst,
            idle_timeout=0, hard_timeout=0,
        ))

    def _install_udp_flow(self, dp, src_ip, dst_ip, udp_port,
                           out_port, priority):
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        match = parser.OFPMatch(
            eth_type=0x0800, ip_proto=17,
            udp_dst=udp_port,
            ipv4_src=src_ip, ipv4_dst=dst_ip,
        )
        actions = [parser.OFPActionOutput(out_port)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, command=ofproto.OFPFC_ADD,
            priority=priority, match=match, instructions=inst,
            idle_timeout=0, hard_timeout=0,
        ))

    def _install_tcp_flow(self, dp, src_ip, dst_ip, out_port, priority):
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        match = parser.OFPMatch(
            eth_type=0x0800, ip_proto=6,
            ipv4_src=src_ip, ipv4_dst=dst_ip,
        )
        actions = [parser.OFPActionOutput(out_port)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, command=ofproto.OFPFC_ADD,
            priority=priority, match=match, instructions=inst,
            idle_timeout=0, hard_timeout=0,
        ))


    def _install_arp_to_controller(self, dp):
        parser = dp.ofproto_parser
        ofproto = dp.ofproto
        match = parser.OFPMatch(eth_type=0x0806)
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          ofproto.OFPCML_NO_BUFFER)]
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, command=ofproto.OFPFC_ADD,
            priority=PRIORITY_ARP_TO_CTRL, match=match, instructions=inst,
            idle_timeout=0, hard_timeout=0,
        ))

    def _add_flow(self, dp, priority, match, actions, idle_timeout=0):
        ofproto = dp.ofproto
        parser = dp.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, priority=priority, match=match,
            instructions=inst, idle_timeout=idle_timeout,
        ))

    # ── Port Stats ────────────────────────────────────────────

    def _port_stats_polling_loop(self):
        while self._poll_running:
            time.sleep(STATS_POLL_INTERVAL)
            if not self.datapaths:
                continue
            for dpid, dp in list(self.datapaths.items()):
                try:
                    req = dp.ofproto_parser.OFPPortStatsRequest(
                        dp, 0, dp.ofproto.OFPP_ANY)
                    dp.send_msg(req)
                except Exception:
                    pass
    def _echo_probe_loop(self):
        """
        Gửi OFP Echo Request đến tất cả switches mỗi 2 giây.
        
        OFP Echo: controller gửi echo request, switch trả echo reply.
        RTT = T(reply) - T(request).
        
        Dùng RTT để tính link delay:
            link_delay(A→B) ≈ |RTT(B) - RTT(A)| / 2
        
        Tại sao chia 2? Vì RTT là round-trip, link delay là one-way.
        Tại sao lấy abs? Vì ta không biết hướng nào có delay lớn hơn.
        """
        while self._poll_running:
            time.sleep(2.0)
            if not self.datapaths:
                continue
 
            # Gửi echo request đến tất cả switches
            for dpid, dp in list(self.datapaths.items()):
                try:
                    parser = dp.ofproto_parser
                    req = parser.OFPEchoRequest(dp, data=b'probe')
                    self._echo_send_times[dpid] = time.time()
                    dp.send_msg(req)
                except Exception:
                    pass
 
            # Đợi replies (100ms đủ cho local Mininet)
            time.sleep(0.1)
 
            # Tính link delays từ echo RTTs
            self._compute_link_delays()
 
    @set_ev_cls(ofp_event.EventOFPEchoReply, MAIN_DISPATCHER)
    def echo_reply_handler(self, ev):
        """Nhận Echo Reply, tính RTT cho switch đó."""
        dpid = ev.msg.datapath.id
        now = time.time()
        send_time = self._echo_send_times.get(dpid)
        if send_time is not None:
            rtt = now - send_time
            self.echo_rtts[dpid] = rtt
 
    def _compute_link_delays(self):
        """
        Tính link delay từ echo RTTs.
        
        Phương pháp:
        Với 2 switches liền kề A, B có RTT: rtt_a, rtt_b
        
        Controller ←──rtt_a/2──→ A ←──link_delay──→ B ←──rtt_b/2──→ Controller
        
        Khi LLDP đi A→B:
            T_total = rtt_a/2 + link_delay + rtt_b/2
        
        Nhưng ta không có T_total trực tiếp.
        Approximation: link_delay ≈ base_delay + |rtt_b - rtt_a| × factor
        
        Trong Mininet (tất cả trên 1 máy):
            rtt_a ≈ rtt_b ≈ 0.1ms (rất nhỏ)
            → |rtt_b - rtt_a| ≈ 0 → không đủ precision
        
        DO ĐÓ: Dùng HYBRID method:
            1. Echo RTT = "liveness check" (switch còn sống không)
            2. tc qdisc read = "delay thật" (đọc từ switch interface)
            
        DelayProber trong mn_env/delay_prober.py sẽ gọi endpoint này
        và fallback sang tc qdisc read nếu echo không đủ precision.
        
        Ở đây ta chỉ lưu echo RTTs, DelayProber sẽ quyết định dùng
        method nào.
        """
        now = time.time()
        # Lưu echo RTTs vào link_delays format
        delays = {}
        for (src_dpid, dst_dpid), src_port in [
            ((dpid, nb_dpid), port)
            for dpid, neighbors in self.port_map.items()
            for nb_dpid, port in neighbors.items()
        ]:
            src_name = DPID_TO_NAME.get(src_dpid)
            dst_name = DPID_TO_NAME.get(dst_dpid)
            if src_name is None or dst_name is None:
                continue
 
            rtt_src = self.echo_rtts.get(src_dpid, 0.001)
            rtt_dst = self.echo_rtts.get(dst_dpid, 0.001)
 
            # Base delay từ topology
            base = LINK_BANDWIDTH_MBPS.get((src_name, dst_name))
            if base is None:
                continue
 
            # Trong Mininet local: echo RTT ≈ 0.1ms cho tất cả switches
            # → |rtt_src - rtt_dst| ≈ 0 → không có ý nghĩa
            # → Dùng base delay + echo health check
            #
            # Delay thật sẽ được đo bởi DelayProber qua tc qdisc read
            # Ở đây chỉ cung cấp echo health data
            echo_diff_ms = abs(rtt_dst - rtt_src) * 1000 / 2
 
            delays[f'{src_name}->{dst_name}'] = {
                'echo_diff_ms': round(echo_diff_ms, 3),
                'rtt_src_ms': round(rtt_src * 1000, 3),
                'rtt_dst_ms': round(rtt_dst * 1000, 3),
                'healthy': rtt_src < 0.5 and rtt_dst < 0.5,
            }
 
        with self._metrics_lock:
            self.measured_link_delays = delays
 
    def get_echo_delays(self) -> dict:
        """Trả về echo-based delay data cho REST API."""
        with self._metrics_lock:
            return dict(self.measured_link_delays)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        dp = ev.msg.datapath
        dpid = dp.id
        now = time.time()
        sw_name = DPID_TO_NAME.get(dpid)
        if sw_name is None:
            return
        if dpid not in self.port_prev_stats:
            self.port_prev_stats[dpid] = {}
        for stat in ev.msg.body:
            port_no = stat.port_no
            if port_no == dp.ofproto.OFPP_LOCAL:
                continue
            prev = self.port_prev_stats[dpid].get(port_no)
            if prev is not None:
                dt = now - prev['ts']
                if dt <= 0:
                    continue
                delta_bytes = max(0, stat.tx_bytes - prev['tx_bytes'])
                delta_drop = max(0, stat.tx_dropped - prev['tx_dropped'])
                delta_pkts = max(0, stat.tx_packets - prev['tx_packets'])
                tx_mbps = (delta_bytes * 8) / (dt * 1e6)
                nb_dpid = None
                for nd, port in self.port_map.get(dpid, {}).items():
                    if port == port_no:
                        nb_dpid = nd
                        break
                if nb_dpid is not None:
                    nb_name = DPID_TO_NAME.get(nb_dpid)
                    if nb_name:
                        bw = LINK_BANDWIDTH_MBPS.get((sw_name, nb_name), 15.0)
                        util = min(tx_mbps / bw, 1.0)
                        drop_rate = delta_drop / delta_pkts if delta_pkts > 0 else 0.0
                        with self._metrics_lock:
                            self.link_metrics[(sw_name, nb_name)] = {
                                'utilization': round(util, 4),
                                'tx_mbps': round(tx_mbps, 3),
                                'drop_rate': round(drop_rate, 4),
                                'timestamp': now,
                            }
            self.port_prev_stats[dpid][port_no] = {
                'tx_bytes': stat.tx_bytes,
                'tx_dropped': stat.tx_dropped,
                'tx_packets': stat.tx_packets,
                'ts': now,
            }

    def get_link_stats(self):
        now = time.time()
        with self._metrics_lock:
            return {
                f'{s}->{d}': {**m, 'age_seconds': round(now - m['timestamp'], 1),
                              'fresh': (now - m['timestamp']) < 10.0}
                for (s, d), m in self.link_metrics.items()
            }

    def get_status(self):
        total = sum(len(v) for v in self.port_map.values())
        return {
            'switches': len(self.datapaths),
            'links_known': total,
            'port_map': {
                DPID_TO_NAME.get(dpid, str(dpid)): {
                    DPID_TO_NAME.get(nb, str(nb)): port
                    for nb, port in neighbors.items()
                }
                for dpid, neighbors in self.port_map.items()
            },
            'host_ports': {
                f'{DPID_TO_NAME.get(dpid, dpid)}:{host}': port
                for (dpid, host), port in self.host_port_map.items()
            },
            'echo_rtts': {
                DPID_TO_NAME.get(dpid, str(dpid)): round(rtt * 1000, 2)
                for dpid, rtt in self.echo_rtts.items()
            },
        }

    def verify_portmap(self):
        total = sum(len(v) for v in self.port_map.values())
        result = {'all_ready': True, 'links_known': total, 'switches': {}}
        for sw_name in ['E1', 'E2', 'E3', 'A1', 'A2', 'A3']:
            dpid = SWITCH_DPID[sw_name]
            hp = self._get_host_port_for(dpid, sw_name, 'SRC' if sw_name.startswith('E') else 'DST')
            sw_ports = list(self.port_map.get(dpid, {}).values())
            ready = hp is not None
            result['switches'][sw_name] = {
                'ready': ready, 'host_port': hp, 'switch_ports': sw_ports}
            if not ready:
                result['all_ready'] = False
        return result


# ── REST API ─────────────────────────────────────────────────

class DQNRestAPI(ControllerBase):
    def __init__(self, req, link, data, **config):
        super().__init__(req, link, data, **config)
        self.ctrl = data['controller']

    @route('status', '/dqn/status', methods=['GET'])
    def status(self, req, **_):
        return self._json(self.ctrl.get_status())

    @route('verify_portmap', '/dqn/verify_portmap', methods=['GET'])
    def verify_portmap(self, req, **_):
        return self._json(self.ctrl.verify_portmap())

    @route('install', '/dqn/install_path', methods=['POST'])
    def install_path(self, req, **_):
        try:
            path = json.loads(req.body).get('path', [])
            return self._json(self.ctrl.install_path(path, PRIORITY_DQN_ICMP))
        except Exception as e:
            return Response(status=500, body=json.dumps({'error': str(e)}).encode())
        
    @route('link_delays', '/dqn/link_delays', methods=['GET'])
    def link_delays(self, req, **_):
        """
        REST endpoint trả về echo delay data.
        
        DelayProber gọi endpoint này, rồi quyết định dùng
        echo data hay fallback sang tc qdisc read.
        """
        return self._json(self.ctrl.get_echo_delays())

    @route('install_ospf', '/dqn/install_ospf_path', methods=['POST'])
    def install_ospf_path(self, req, **_):
        try:
            path = json.loads(req.body).get('path', [])
            return self._json(self.ctrl.install_path(path, PRIORITY_OSPF_ICMP))
        except Exception as e:
            return Response(status=500, body=json.dumps({'error': str(e)}).encode())

    @route('clear', '/dqn/clear_flows', methods=['POST'])
    def clear_flows(self, req, **_):
        return self._json({'success': self.ctrl.clear_all_flows()})

    @route('clear_icmp', '/dqn/clear_icmp_flows', methods=['POST'])
    def clear_icmp_flows(self, req, **_):
        return self._json({'success': self.ctrl.clear_icmp_flows()})

    @route('link_stats', '/dqn/link_stats', methods=['GET'])
    def link_stats(self, req, **_):
        return self._json(self.ctrl.get_link_stats())

    @route('link_stats_single', '/dqn/link_stats/<src>/<dst>', methods=['GET'])
    def link_stats_single(self, req, src, dst, **_):
        with self.ctrl._metrics_lock:
            key = (src, dst)
            if key in self.ctrl.link_metrics:
                return self._json({'link': f'{src}->{dst}', **self.ctrl.link_metrics[key]})
        return Response(status=404, body=json.dumps({'error': 'not found'}).encode())

    @route('portmap', '/dqn/portmap', methods=['GET'])
    def portmap(self, req, **_):
        return self._json(self.ctrl.get_status())

    @route('install_bg', '/dqn/install_background', methods=['POST'])
    def install_background(self, req, **_):
        try:
            data = json.loads(req.body)
            path = data.get('path', ['SRC', 'E2', 'C2', 'A2', 'DST'])
            port = data.get('udp_port', 5001)
            return self._json(self.ctrl.install_background_path(path, port))
        except Exception as e:
            return Response(status=500, body=json.dumps({'error': str(e)}).encode())

    @route('install_cg', '/dqn/install_congestion_flow', methods=['POST'])
    def install_congestion_flow(self, req, **_):
        try:
            data = json.loads(req.body)
            return self._json(self.ctrl.install_congestion_flow(
                path_nodes=data['path'],
                src_ip=data['src_ip'],
                dst_ip=data['dst_ip'],
                udp_port=data['udp_port'],
                priority=data.get('priority', PRIORITY_CONGESTION),
            ))
        except Exception as e:
            return Response(status=500, body=json.dumps({'error': str(e)}).encode())

    @route('clear_cg', '/dqn/clear_congestion_flows', methods=['POST'])
    def clear_congestion_flows(self, req, **_):
        return self._json({'success': self.ctrl.clear_congestion_flows()})

    @staticmethod
    def _json(data):
        return Response(content_type='application/json',
                        body=json.dumps(data, indent=2).encode())