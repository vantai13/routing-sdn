# mn_env/net_setup.py
"""
PHASE B: Thêm setup cho congestion hosts (h_cg1, h_cg2, h_cg3).
"""

import time
import requests
from typing import Optional

from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.link import TCLink
from mininet.log import setLogLevel
from mn_env.node_registry import get_registry

from mn_env.topology_mininet import FatTreeTopo
from mn_env.config import (
    RYU_BASE_URL, HOST_IP, HOST_MAC, CG_HOSTS,
    MIN_LINKS_KNOWN, SWITCH_DPID
)


class MininetSession:

    def __init__(self, log_level: str = 'warning'):
        self.log_level = log_level
        self.net: Optional[Mininet] = None
        self._reg = get_registry()

    def start(self) -> 'MininetSession':
        setLogLevel(self.log_level)
        topo = FatTreeTopo()
        self.net = Mininet(
            topo=topo,
            controller=RemoteController('ryu', ip='127.0.0.1', port=6633),
            switch=OVSSwitch,
            link=TCLink,
            autoSetMacs=True,
        )
        self.net.start()
        self._configure()
        return self

    def stop(self):
        if self.net:
            try:
                self.net.stop()
            except Exception:
                pass
            self.net = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    def _configure(self):
        self._disable_stp()
        self._disable_ipv6()
        self._setup_arp()
        self._setup_host_routes()
        self._setup_congestion_hosts()   # ← MỚI

    def _disable_stp(self):
        for sw_name in SWITCH_DPID:
            sw = self.net.get(sw_name.lower())
            if sw:
                sw.cmd(f'ovs-vsctl set bridge {sw_name.lower()} stp_enable=false 2>/dev/null')

    def _disable_ipv6(self):
        for host_name in ['h_src', 'h_dst', 'h_cg1', 'h_cg2', 'h_cg3']:
            h = self.net.get(host_name)
            if h:
                h.cmd('sysctl -w net.ipv6.conf.all.disable_ipv6=1 >/dev/null 2>&1')
                h.cmd('sysctl -w net.ipv6.conf.default.disable_ipv6=1 >/dev/null 2>&1')

    def _setup_arp(self):
        """Set static ARP PERMANENT trên main hosts."""
        h_src = self.net.get('h_src')
        h_dst = self.net.get('h_dst')

        for intf in h_src.intfList():
            if intf.name != 'lo':
                h_src.cmd(f'ip neigh replace {HOST_IP["DST"]} '
                         f'lladdr {HOST_MAC["DST"]} dev {intf.name} nud permanent')
        for intf in h_dst.intfList():
            if intf.name != 'lo':
                h_dst.cmd(f'ip neigh replace {HOST_IP["SRC"]} '
                         f'lladdr {HOST_MAC["SRC"]} dev {intf.name} nud permanent')

    def _setup_host_routes(self):
        h_src = self.net.get('h_src')
        h_dst = self.net.get('h_dst')
        h_src.cmd(f'ip route del {HOST_IP["DST"]} 2>/dev/null; true')
        h_dst.cmd(f'ip route del {HOST_IP["SRC"]} 2>/dev/null; true')

    def _setup_congestion_hosts(self):
        """
        Setup ARP tĩnh và routes cho congestion hosts.

        h_cg1 (10.0.1.1) ↔ h_cg3 (10.0.1.3)
        h_cg2 (10.0.1.2) ↔ h_cg3 (10.0.1.3)
        """
        cg_hosts = {}
        for name in ['h_cg1', 'h_cg2', 'h_cg3']:
            h = self.net.get(name)
            if h:
                cg_hosts[name] = h
                # Disable IPv6
                h.cmd('sysctl -w net.ipv6.conf.all.disable_ipv6=1 >/dev/null 2>&1')

        # Setup ARP tĩnh giữa tất cả congestion hosts
        for name_a, host_a in cg_hosts.items():
            info_a = CG_HOSTS[name_a]
            for name_b, host_b in cg_hosts.items():
                if name_a == name_b:
                    continue
                info_b = CG_HOSTS[name_b]
                intf = host_a.defaultIntf()
                if intf:
                    host_a.cmd(
                        f'ip neigh replace {info_b["ip"]} '
                        f'lladdr {info_b["mac"]} dev {intf.name} nud permanent'
                    )

        # Setup route: congestion hosts thuộc subnet 10.0.1.0/24
        for name, host in cg_hosts.items():
            intf = host.defaultIntf()
            if intf:
                host.cmd(f'ip route replace 10.0.1.0/24 dev {intf.name}')

        print(f'  [Setup] Congestion hosts configured: {list(cg_hosts.keys())}')

    def force_path_routes(self, path: list) -> bool:
        """Di chuyển IP sang đúng interface — KHÔNG flush ARP."""
        try:
            h_src = self._reg.net_get(self.net, 'SRC')
            h_dst = self._reg.net_get(self.net, 'DST')
            first_hop = self._reg.net_get(self.net, path[1])
            last_hop  = self._reg.net_get(self.net, path[-2])

            src_intf = h_src.connectionsTo(first_hop)[0][0].name
            dst_intf = h_dst.connectionsTo(last_hop)[0][0].name

            for intf in h_src.intfList():
                if intf.name != 'lo':
                    h_src.cmd(f'ifconfig {intf.name} 0.0.0.0')
            for intf in h_dst.intfList():
                if intf.name != 'lo':
                    h_dst.cmd(f'ifconfig {intf.name} 0.0.0.0')

            h_src.cmd(f'ifconfig {src_intf} 10.0.0.1 netmask 255.255.255.0')
            h_dst.cmd(f'ifconfig {dst_intf} 10.0.0.2 netmask 255.255.255.0')

            h_src.cmd(f'ip route replace 10.0.0.2 dev {src_intf}')
            h_dst.cmd(f'ip route replace 10.0.0.1 dev {dst_intf}')

            src_mac_real = h_src.intf(src_intf).MAC()
            dst_mac_real = h_dst.intf(dst_intf).MAC()

            h_src.cmd(f'ip neigh replace 10.0.0.2 lladdr {dst_mac_real} '
                     f'dev {src_intf} nud permanent')
            h_dst.cmd(f'ip neigh replace 10.0.0.1 lladdr {src_mac_real} '
                     f'dev {dst_intf} nud permanent')

            print(f"  [RouteForce] ✓ SRC→{path[1]} via {src_intf}, "
                  f"DST←{path[-2]} via {dst_intf}")
            return True
        except Exception as e:
            print(f"  [RouteForce] ✗ Error: {e}")
            return False

    def wait_for_ryu(self, timeout_s: int = 120) -> bool:
        print(f'  Đợi Ryu (tối đa {timeout_s}s, cần {MIN_LINKS_KNOWN} links)...')
        start = time.time()
        last_links = -1
        while time.time() - start < timeout_s:
            try:
                resp = requests.get(f'{RYU_BASE_URL}/dqn/status', timeout=3)
                d = resp.json()
                n_sw = d.get('switches', 0)
                n_lk = d.get('links_known', 0)
                if n_lk != last_links:
                    elapsed = int(time.time() - start)
                    print(f'  [{elapsed:2d}s] switches={n_sw}/10, links={n_lk}/{MIN_LINKS_KNOWN}')
                    last_links = n_lk
                if n_sw >= 10 and n_lk >= MIN_LINKS_KNOWN:
                    r2 = requests.get(f'{RYU_BASE_URL}/dqn/verify_portmap', timeout=3)
                    if r2.json().get('all_ready'):
                        print(f'  ✓ Ryu ready! ({int(time.time()-start)}s)')
                        return True
            except Exception:
                pass
            time.sleep(2)
        print(f'  ✗ Ryu timeout {timeout_s}s')
        return False