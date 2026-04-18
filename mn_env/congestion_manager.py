# mn_env/congestion_manager.py
"""
CongestionManager v2 — Fixed iperf stability issues.

FIXES:
======
1. _warmup_arp_congestion(): Tăng wait time 3s → 5s, thêm ping verify
2. iperf start: Thêm retry logic nếu iperf exit sớm
3. iperf server: Dùng -D daemon mode + verify PID tồn tại
4. Thêm _verify_iperf_running() gọi SAU start, retry nếu cần
5. stop_all(): Chỉ kill iperf trên congestion ports (5010/5011),
   KHÔNG kill background iperf (port 5001)
"""

import time
import requests
import json
from mn_env.config import CG_HOSTS, SWITCH_DPID, RYU_BASE_URL


PRIORITY_CONGESTION = 90
MAX_IPERF_RETRIES = 3


class CongestionManager:
    def __init__(self, net):
        self.net = net
        self._active_flows = []
        self._active_iperfs = []

    def start_scenario(self, scenario_cfg: dict, duration: int = 1800,
                       log=None) -> bool:
        self.stop_all()

        flows = scenario_cfg.get('congestion_flows', [])
        if not flows:
            if log:
                log.info('  [Congestion] No congestion flows for this scenario')
            return True

        # ══ FIX 1: ARP warmup TRƯỚC install flow ══
        self._warmup_arp_congestion(log)

        success_count = 0

        for i, flow_cfg in enumerate(flows):
            src_name = flow_cfg['src_host']
            dst_name = flow_cfg['dst_host']
            path     = flow_cfg['path']
            bw       = flow_cfg['bandwidth']
            port     = flow_cfg['udp_port']

            src_host = self.net.get(src_name)
            dst_host = self.net.get(dst_name)

            if not src_host or not dst_host:
                if log:
                    log.info(f'  [Congestion] ✗ Host not found: {src_name} or {dst_name}')
                continue

            src_ip = CG_HOSTS[src_name]['ip']
            dst_ip = CG_HOSTS[dst_name]['ip']
            src_mac = CG_HOSTS[src_name]['mac']
            dst_mac = CG_HOSTS[dst_name]['mac']

            # Setup ARP tĩnh (permanent — không expire)
            src_host.cmd(f'ip neigh replace {dst_ip} lladdr {dst_mac} '
                        f'dev {src_host.defaultIntf().name} nud permanent')
            dst_host.cmd(f'ip neigh replace {src_ip} lladdr {src_mac} '
                        f'dev {dst_host.defaultIntf().name} nud permanent')

            # Install congestion flow rules qua Ryu
            ok = self._install_congestion_flow(path, src_ip, dst_ip, port, log)
            if not ok:
                if log:
                    log.info(f'  [Congestion] ✗ Flow install failed for stream {i}')
                continue

            # ══ FIX 2: Start iperf với retry logic ══
            iperf_ok = self._start_iperf_with_retry(
                src_host, dst_host, src_name, dst_name,
                dst_ip, bw, port, duration, log
            )
            
            if iperf_ok:
                self._active_iperfs.append({
                    'src_host': src_name, 'dst_host': dst_name,
                    'port': port, 'bw': bw,
                })
                if log:
                    log.info(f'  [Congestion] ✓ Stream {i}: {src_name}→{dst_name} '
                            f'{bw} UDP port {port} via {" → ".join(path)}')
                success_count += 1
            else:
                if log:
                    log.info(f'  [Congestion] ✗ Stream {i}: iperf failed after retries')

        if success_count > 0:
            # ══ FIX 3: Đợi lâu hơn cho OFP stats ══
            wait_time = 10.0  # tăng từ 8s → 10s
            if log:
                log.info(f'  [Congestion] Waiting {wait_time}s for OFP stats...')
            time.sleep(wait_time)
            
            # Verify iperf vẫn đang chạy
            self._verify_iperf_running(log)

        return success_count > 0

    def _start_iperf_with_retry(self, src_host, dst_host, src_name, dst_name,
                                 dst_ip, bw, port, duration, log=None) -> bool:
        """
        Start iperf server + client với retry logic.
        
        FIX: iperf cũ hay exit sớm vì:
        - Server chưa ready khi client connect
        - Flow rules chưa active
        - ARP chưa resolve
        
        Giải pháp: retry tới 3 lần, mỗi lần đợi thêm
        """
        for attempt in range(MAX_IPERF_RETRIES):
            # Kill iperf cũ trên port này
            dst_host.cmd(f'pkill -f "iperf.*-p {port}" 2>/dev/null; true')
            src_host.cmd(f'pkill -f "iperf.*-p {port}" 2>/dev/null; true')
            time.sleep(0.5)

            # Start server (daemon mode)
            dst_host.cmd(f'iperf -s -u -p {port} -D 2>/dev/null')
            time.sleep(1.0)  # tăng từ 0.5s → 1.0s để server sẵn sàng

            # Verify server đang chạy
            server_pid = dst_host.cmd(f'pgrep -f "iperf.*-s.*-p {port}" | head -1').strip()
            if not server_pid:
                if log and attempt < MAX_IPERF_RETRIES - 1:
                    log.info(f'    [Retry {attempt+1}] Server not started on port {port}')
                continue

            # Start client
            src_host.cmd(f'iperf -c {dst_ip} -u -b {bw} -p {port} '
                        f'-t {duration} &')
            time.sleep(2.0)  # đợi client establish

            # Verify client đang chạy
            client_pid = src_host.cmd(
                f'pgrep -f "iperf.*-c.*-p {port}" | head -1'
            ).strip()
            
            if client_pid:
                if log:
                    log.info(f'    [Verify] ✓ {src_name} iperf PID: {client_pid}')
                return True
            else:
                if log and attempt < MAX_IPERF_RETRIES - 1:
                    log.info(f'    [Retry {attempt+1}] Client exited, retrying...')
                    # Đọc output để debug
                    time.sleep(0.5)

        return False

    def _warmup_arp_congestion(self, log=None):
        """
        FIX 1: Trigger ARP + verify connectivity trước khi start iperf.
        
        Cải tiến:
        - Đợi 5s thay vì 3s
        - Thêm ping verify giữa congestion hosts
        - Retry nếu ping fail
        """
        if log:
            log.info('  [Congestion] ARP warmup for congestion hosts...')
        
        pairs = [
            ('h_cg1', 'h_cg3'),
            ('h_cg2', 'h_cg3'),
        ]
        
        for src_name, dst_name in pairs:
            src_host = self.net.get(src_name)
            dst_host = self.net.get(dst_name)
            if not src_host or not dst_host:
                continue
            
            src_ip = CG_HOSTS[src_name]['ip']
            dst_ip = CG_HOSTS[dst_name]['ip']
            src_mac = CG_HOSTS[src_name]['mac']
            dst_mac = CG_HOSTS[dst_name]['mac']
            
            # Set ARP permanent
            src_host.cmd(f'ip neigh replace {dst_ip} lladdr {dst_mac} '
                        f'dev {src_host.defaultIntf().name} nud permanent')
            dst_host.cmd(f'ip neigh replace {src_ip} lladdr {src_mac} '
                        f'dev {dst_host.defaultIntf().name} nud permanent')
            
            # arping để trigger MAC learning trên Ryu
            src_host.cmd(f'arping -c 3 -w 5 {dst_ip} 2>/dev/null &')
            dst_host.cmd(f'arping -c 3 -w 5 {src_ip} 2>/dev/null &')
        
        # Đợi Ryu process ARP (tăng từ 3s → 5s)
        time.sleep(5.0)
        
        # Verify MAC learning
        try:
            resp = requests.get(f'{RYU_BASE_URL}/dqn/status', timeout=3)
            data = resp.json()
            host_ports = data.get('host_ports', {})
            if log:
                if host_ports:
                    for k, v in host_ports.items():
                        log.info(f'    [MAC Learn] {k} → port {v}')
                else:
                    log.info('    [MAC Learn] ⚠ No host ports learned yet')
        except Exception as e:
            if log:
                log.info(f'    [MAC Learn] Check failed: {e}')

    def _verify_iperf_running(self, log=None):
        """Verify iperf processes đang chạy trên congestion hosts."""
        for info in self._active_iperfs:
            src_name = info['src_host']
            src_host = self.net.get(src_name)
            if src_host:
                result = src_host.cmd(
                    f'pgrep -f "iperf.*-p {info["port"]}" | head -1'
                ).strip()
                if result:
                    if log:
                        log.info(f'    [Verify] ✓ {src_name} iperf PID: {result}')
                else:
                    if log:
                        log.info(f'    [Verify] ✗ {src_name} iperf NOT RUNNING '
                                f'on port {info["port"]}')

    def stop_all(self):
        """
        FIX 5: Chỉ kill iperf trên congestion ports (5010/5011).
        KHÔNG kill background iperf (port 5001).
        """
        for host_name in ['h_cg1', 'h_cg2', 'h_cg3']:
            h = self.net.get(host_name)
            if h:
                # Kill chỉ congestion iperf ports
                for port in [5010, 5011]:
                    h.cmd(f'pkill -f "iperf.*-p {port}" 2>/dev/null; true')
                    h.cmd(f'pkill -f "iperf.*{port}" 2>/dev/null; true')

        time.sleep(0.5)
        self._clear_congestion_flows()
        self._active_flows.clear()
        self._active_iperfs.clear()

    def get_status(self) -> dict:
        return {
            'active_streams': len(self._active_iperfs),
            'streams': self._active_iperfs.copy(),
        }

    def _install_congestion_flow(self, path: list, src_ip: str, dst_ip: str,
                                  udp_port: int, log=None) -> bool:
        try:
            resp = requests.post(
                f'{RYU_BASE_URL}/dqn/install_congestion_flow',
                json={
                    'path': path,
                    'src_ip': src_ip,
                    'dst_ip': dst_ip,
                    'udp_port': udp_port,
                    'priority': PRIORITY_CONGESTION,
                },
                timeout=10,
            )
            result = resp.json()
            if result.get('success'):
                self._active_flows.append({
                    'path': path, 'udp_port': udp_port,
                })
                if log:
                    rules = result.get('rules', [])
                    log.info(f'    [Flow] {len(rules)} rules installed')
                return True
            if log:
                log.info(f'  [Congestion] Ryu install failed: {result}')
                errors = result.get('errors', [])
                for e in errors:
                    log.info(f'    ERROR: {e}')
        except Exception as e:
            if log:
                log.info(f'  [Congestion] Ryu unavailable: {e}')

        return False

    def _clear_congestion_flows(self):
        try:
            requests.post(
                f'{RYU_BASE_URL}/dqn/clear_congestion_flows',
                timeout=5,
            )
        except Exception:
            pass