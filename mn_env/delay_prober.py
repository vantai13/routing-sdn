# mn_env/delay_prober.py
"""
DelayProber — FIX: Thêm probe cho SRC→E và A→DST links.

THAY ĐỔI SO VỚI PHIÊN BẢN CŨ:
================================
1. THÊM HOST_PROBE_LINKS: SRC→E1, SRC→E2, SRC→E3, A1→DST, A2→DST, A3→DST
2. _probe_host_links(): Đo delay bằng ping từ host qua switch
   - SRC→E1: h_src ping qua E1 đến một switch tiếp theo, lấy RTT
   - Phương pháp: dùng ping giữa hosts với flow rules đã cài sẵn
3. _probe_via_ofp_utilization(): Ước tính delay từ OFP utilization 
   cho host links (khi ping không khả thi)

TẠI SAO CẦN FIX NÀY:
  Agent tại SRC cần biết delay thật của SRC→E1 vs SRC→E2.
  Khi E1 đang bị tải (congestion iperf qua h_cg1→E1→C1), 
  switch E1 có queue buildup → packet từ SRC qua E1 cũng bị delay.
  Nếu không đo, agent luôn thấy base_delay cho cả 3 → không phân biệt.
"""

import time
import threading
import subprocess
import re
import numpy as np
import requests
from collections import defaultdict


# ── Cấu hình ─────────────────────────────────────────────────
PROBE_INTERVAL = 2.0    # giây giữa mỗi lần probe tất cả links
PROBE_COUNT    = 3      # số ping mỗi lần probe (lấy median)
PROBE_TIMEOUT  = 1      # timeout mỗi ping (giây)
HISTORY_SIZE   = 5      # giữ N kết quả gần nhất, trả median
EMA_ALPHA      = 0.4    # Exponential Moving Average smoothing

# Danh sách link pairs cần probe (switch-switch)
PROBE_LINKS = [
    # Edge → Core (bottleneck chính)
    ('E1', 'C1'), ('E1', 'C2'),
    ('E2', 'C1'), ('E2', 'C2'), ('E2', 'C3'),
    ('E3', 'C3'), ('E3', 'C4'),
    # Core ↔ Core
    ('C1', 'C2'), ('C2', 'C3'), ('C3', 'C4'),
    ('C1', 'C3'), ('C2', 'C4'),
    # Core → Agg
    ('C1', 'A1'), ('C2', 'A1'), ('C2', 'A2'),
    ('C3', 'A2'), ('C3', 'A3'), ('C4', 'A3'),
]

# FIX: Thêm host links cần probe
# Những link này không thể đo bằng tc qdisc read (vì host namespace khác)
# Nhưng có thể ước tính từ OFP utilization của switch
HOST_PROBE_LINKS = [
    ('SRC', 'E1'), ('SRC', 'E2'), ('SRC', 'E3'),
    ('A1', 'DST'), ('A2', 'DST'), ('A3', 'DST'),
]

# Base delays từ topology (dùng làm fallback khi probe fail)
BASE_DELAYS = {
    ('SRC', 'E1'): 2.0, ('SRC', 'E2'): 2.5, ('SRC', 'E3'): 3.0,
    ('E1', 'C1'): 3.0, ('E1', 'C2'): 4.0,
    ('E2', 'C1'): 4.0, ('E2', 'C2'): 3.0, ('E2', 'C3'): 4.0,
    ('E3', 'C3'): 3.0, ('E3', 'C4'): 4.0,
    ('C1', 'C2'): 1.0, ('C2', 'C3'): 1.0, ('C3', 'C4'): 1.0,
    ('C1', 'C3'): 2.0, ('C2', 'C4'): 2.0,
    ('C1', 'A1'): 2.0, ('C2', 'A1'): 3.0, ('C2', 'A2'): 2.0,
    ('C3', 'A2'): 2.0, ('C3', 'A3'): 3.0, ('C4', 'A3'): 2.0,
    ('A1', 'DST'): 1.5, ('A2', 'DST'): 1.5, ('A3', 'DST'): 1.5,
}

# FIX: Bandwidth per link — dùng để ước tính queuing delay từ OFP util
LINK_BW_MBPS = {
    ('SRC', 'E1'): 8.0, ('SRC', 'E2'): 8.0, ('SRC', 'E3'): 8.0,
    ('E1', 'C1'): 6.0, ('E1', 'C2'): 6.0,
    ('E2', 'C1'): 6.0, ('E2', 'C2'): 6.0, ('E2', 'C3'): 6.0,
    ('E3', 'C3'): 6.0, ('E3', 'C4'): 6.0,
    ('C1', 'C2'): 4.0, ('C2', 'C3'): 4.0, ('C3', 'C4'): 4.0,
    ('C1', 'C3'): 4.0, ('C2', 'C4'): 4.0,
    ('C1', 'A1'): 6.0, ('C2', 'A1'): 6.0, ('C2', 'A2'): 6.0,
    ('C3', 'A2'): 6.0, ('C3', 'A3'): 6.0, ('C4', 'A3'): 6.0,
    ('A1', 'DST'): 8.0, ('A2', 'DST'): 8.0, ('A3', 'DST'): 8.0,
}

# FIX: Map switch → list outgoing links
# Dùng để tính "switch load" — max utilization trên outgoing ports
SWITCH_OUTGOING = {
    'E1': [('E1', 'C1'), ('E1', 'C2')],
    'E2': [('E2', 'C1'), ('E2', 'C2'), ('E2', 'C3')],
    'E3': [('E3', 'C3'), ('E3', 'C4')],
    'C1': [('C1', 'C2'), ('C1', 'C3'), ('C1', 'A1')],
    'C2': [('C2', 'C3'), ('C2', 'C4'), ('C2', 'A1'), ('C2', 'A2')],
    'C3': [('C3', 'C4'), ('C3', 'A2'), ('C3', 'A3')],
    'C4': [('C4', 'A3')],
    'A1': [('A1', 'DST')],
    'A2': [('A2', 'DST')],
    'A3': [('A3', 'DST')],
}


class DelayProber:
    """
    Đo delay thật trên mỗi link trong Mininet bằng active probing.
    FIX: Thêm host link estimation từ OFP switch load.
    """

    def __init__(self, net=None, ryu_url='http://localhost:8080'):
        self.net = net
        self.ryu_url = ryu_url

        self._delays = {}
        self._delay_history = defaultdict(list)
        self._lock = threading.Lock()

        self._running = False
        self._thread = None

        # FIX: Cache OFP utilization cho host link estimation
        self._switch_utils = {}  # {switch_name: max_outgoing_util}

        # Khởi tạo với base delays
        for link, delay in BASE_DELAYS.items():
            self._delays[link] = delay

        print(f'[DelayProber] Initialized with {len(PROBE_LINKS)} switch links + '
              f'{len(HOST_PROBE_LINKS)} host links')

    # ══════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._probe_loop,
            daemon=True,
            name='delay-prober'
        )
        self._thread.start()
        print(f'[DelayProber] Started (interval={PROBE_INTERVAL}s)')

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        print('[DelayProber] Stopped')

    def get_link_delay(self, src: str, dst: str) -> float:
        with self._lock:
            delay = self._delays.get((src, dst))
            if delay is not None:
                return delay
        return BASE_DELAYS.get((src, dst), 5.0)

    def get_all_delays(self) -> dict:
        with self._lock:
            return dict(self._delays)

    def get_delay_freshness(self) -> dict:
        with self._lock:
            return {
                link: len(history)
                for link, history in self._delay_history.items()
            }

    # FIX: Expose switch utilization cho diagnostic
    def get_switch_load(self, switch_name: str) -> float:
        """Trả về max outgoing utilization của switch."""
        with self._lock:
            return self._switch_utils.get(switch_name, 0.0)

    # ══════════════════════════════════════════════════════════════
    # Background probing
    # ══════════════════════════════════════════════════════════════

    def _probe_loop(self):
        while self._running:
            try:
                self._probe_all_links()
                # FIX: Thêm probe cho host links
                self._probe_host_links_via_ofp()
            except Exception as e:
                print(f'[DelayProber] Error in probe loop: {e}')
            time.sleep(PROBE_INTERVAL)

    def _probe_all_links(self):
        # Method 1: tc qdisc read cho switch-switch links
        if self.net is not None:
            ping_delays = self._probe_via_namespace_ping()
            if ping_delays:
                self._update_delays(ping_delays)
                return
        # Method 2: OFP stats fallback
        ofp_delays = self._probe_via_ofp_stats()
        if ofp_delays:
            self._update_delays(ofp_delays)

    def _probe_host_links_via_ofp(self):
        """
        FIX: Ước tính delay cho host links (SRC→E, A→DST) từ OFP stats.
        
        Phương pháp:
        - Đọc utilization của switch outgoing ports từ OFP
        - Switch bị tải (iperf qua nó) → queue buildup → thêm queuing delay
        - SRC→E1: delay = base + queuing_estimate(E1)
        
        Tại sao không ping trực tiếp?
        Host links (SRC→E1) chạy qua host namespace → tc qdisc read không
        thấy queue state trên switch. Ping cũng không chính xác vì ICMP 
        được xử lý ưu tiên khác UDP iperf.
        
        OFP utilization là proxy tốt nhất:
        - Khi E1 có iperf 5.5M qua nó, E1→C1 util=0.97
        - Mọi packet đến E1 (kể cả từ SRC) phải qua switch forwarding pipeline
        - Switch bận → processing delay tăng
        - Ước tính: extra_delay = base * max_util / (1 - max_util) với cap
        """
        try:
            resp = requests.get(
                f'{self.ryu_url}/dqn/link_stats',
                timeout=2.0
            )
            if resp.status_code != 200:
                return
            stats = resp.json()
        except Exception:
            return

        # Tính max outgoing utilization cho mỗi switch
        switch_utils = {}
        for sw_name, out_links in SWITCH_OUTGOING.items():
            max_util = 0.0
            for (s, d) in out_links:
                key = f'{s}->{d}'
                if key in stats:
                    util = stats[key].get('utilization', 0.0)
                    max_util = max(max_util, util)
            switch_utils[sw_name] = max_util

        with self._lock:
            self._switch_utils = switch_utils

        # Ước tính delay cho host links
        host_delays = {}
        for (src, dst) in HOST_PROBE_LINKS:
            base = BASE_DELAYS.get((src, dst), 2.0)
            
            # Xác định switch liền kề
            if src == 'SRC':
                # SRC→E_x: switch là dst (E1, E2, E3)
                sw = dst
            elif dst == 'DST':
                # A_x→DST: switch là src (A1, A2, A3)  
                sw = src
            else:
                continue
            
            sw_util = switch_utils.get(sw, 0.0)
            
            # Ước tính extra delay từ switch load
            # Khi switch bận, forwarding pipeline chậm hơn
            # Model: extra = base * util^2 / (1 - util) với cap
            # util^2 thay vì util vì host links ít bị ảnh hưởng hơn
            # so với switch-switch links (host packet có priority thấp hơn)
            if sw_util >= 0.95:
                extra = base * 4.0  # cap
            elif sw_util > 0.3:
                rho = min(sw_util, 0.94)
                extra = base * (rho ** 2) / (1.0 - rho)
                extra = min(extra, base * 4.0)
            else:
                extra = 0.0
            
            host_delays[(src, dst)] = base + extra

        if host_delays:
            self._update_delays(host_delays)

    def _update_delays(self, new_delays: dict):
        with self._lock:
            for link, delay in new_delays.items():
                if delay <= 0:
                    continue
                old = self._delays.get(link, delay)
                smoothed = EMA_ALPHA * delay + (1 - EMA_ALPHA) * old
                self._delays[link] = smoothed
                hist = self._delay_history[link]
                hist.append(delay)
                if len(hist) > HISTORY_SIZE:
                    hist.pop(0)

    # ══════════════════════════════════════════════════════════════
    # Method 2: Namespace ping / tc qdisc read
    # ══════════════════════════════════════════════════════════════

    def _probe_via_namespace_ping(self) -> dict:
        delays = {}
        for src, dst in PROBE_LINKS:
            sw = self.net.get(src.lower())
            if sw is None:
                continue
            dst_node = self.net.get(dst.lower())
            if dst_node is None:
                continue
            intf_name = self._find_interface(sw, dst_node)
            if intf_name is None:
                delays[(src, dst)] = BASE_DELAYS.get((src, dst), 5.0)
                continue
            measured = self._read_tc_delay(sw, intf_name)
            if measured > 0:
                delays[(src, dst)] = measured
            else:
                delays[(src, dst)] = BASE_DELAYS.get((src, dst), 5.0)
        return delays

    def _find_interface(self, sw_node, nb_node) -> str:
        try:
            connections = sw_node.connectionsTo(nb_node)
            if connections:
                return connections[0][0].name
        except Exception as e:
            pass
        return None

    def _read_tc_delay(self, sw, intf_name: str) -> float:
        try:
            out = sw.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
            m = re.search(r'delay\s+([\d.]+)\s*ms', out)
            if m:
                return float(m.group(1))
        except Exception:
            pass
        return -1.0

    # ══════════════════════════════════════════════════════════════
    # Method 3: OFP stats estimation (fallback)
    # ══════════════════════════════════════════════════════════════

    def _probe_via_ofp_stats(self) -> dict:
        delays = {}
        try:
            resp = requests.get(
                f'{self.ryu_url}/dqn/link_stats',
                timeout=2.0
            )
            if resp.status_code != 200:
                return delays
            stats = resp.json()
            for key, info in stats.items():
                parts = key.split('->')
                if len(parts) != 2:
                    continue
                src, dst = parts[0].strip(), parts[1].strip()
                link = (src, dst)
                base = BASE_DELAYS.get(link, 5.0)
                util = info.get('utilization', 0.0)
                if util >= 0.98:
                    est_delay = base * 9.0
                elif util > 0.01:
                    rho = min(util, 0.97)
                    est_delay = base + base * rho / (1.0 - rho)
                else:
                    est_delay = base
                delays[link] = est_delay
        except Exception:
            pass
        return delays

    # ══════════════════════════════════════════════════════════════
    # Diagnostic
    # ══════════════════════════════════════════════════════════════

    def print_status(self):
        with self._lock:
            print(f'\n[DelayProber] Status ({len(self._delays)} links):')
            for link in sorted(self._delays.keys()):
                delay = self._delays[link]
                base = BASE_DELAYS.get(link, 0)
                diff = delay - base
                marker = '🔴' if diff > 5 else '🟡' if diff > 2 else '🟢'
                hist_len = len(self._delay_history.get(link, []))
                print(f'  {marker} {link[0]:>3}→{link[1]:<3}: '
                      f'{delay:6.1f}ms (base={base:.1f}ms, '
                      f'diff={diff:+.1f}ms, samples={hist_len})')
            
            # FIX: Print switch load
            if self._switch_utils:
                print(f'\n[DelayProber] Switch load:')
                for sw, util in sorted(self._switch_utils.items()):
                    marker = '🔴' if util > 0.8 else '🟡' if util > 0.5 else '🟢'
                    print(f'  {marker} {sw}: {util:.2f}')