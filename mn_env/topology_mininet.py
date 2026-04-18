# mn_env/topology_mininet.py
"""
FatTreeTopo — PHASE C: Giảm queue size để congestion ảnh hưởng ICMP.

THAY ĐỔI CHÍNH:
  max_queue_size: 100 → 15 cho E→C links (bottleneck)
                  100 → 30 cho các link khác

TẠI SAO GIẢM QUEUE SIZE:
  Với queue 100 packets và link 6Mbps:
    Queue drain time = 100 × 1500B × 8 / 6M = 200ms
    Nhưng queue RẤT HIẾM KHI đầy vì drain rate > arrival rate khi util < 100%
    
  Với queue 15 packets:
    Queue dễ đầy hơn khi burst traffic (iperf gửi burst 10-20 packets)
    → ICMP packet phải đợi ~15 × 1500 × 8 / 6M ≈ 30ms worst case
    → Average wait ≈ 7-15ms khi util > 90%
    → ĐỦ để DQN thấy difference và chọn path khác

  Giá trị 15 được chọn vì:
    - Đủ nhỏ để ICMP bị ảnh hưởng khi congestion > 90%
    - Đủ lớn để không gây packet loss quá nhiều ở normal load
    - Realistic: enterprise switches thường có 32-128 packet buffer per port
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mininet.topo import Topo
from mn_env.config import SWITCH_DPID, TOPOLOGY_EDGES, HOST_IP, HOST_MAC


# Queue sizes theo tier — bottleneck links nhỏ hơn
QUEUE_SIZES = {
    # E→C links: bottleneck, queue nhỏ nhất
    ('E1', 'C1'): 15, ('E1', 'C2'): 15,
    ('E2', 'C1'): 15, ('E2', 'C2'): 15, ('E2', 'C3'): 15,
    ('E3', 'C3'): 15, ('E3', 'C4'): 15,
    # C→C cross-links: cũng nhỏ
    ('C1', 'C2'): 20, ('C2', 'C3'): 20, ('C3', 'C4'): 20,
    ('C1', 'C3'): 20, ('C2', 'C4'): 20,
    # Mặc định cho các link khác
    'default': 30,
}

def _get_queue_size(src: str, dst: str) -> int:
    """Lấy queue size cho link, ưu tiên specific rồi default."""
    return QUEUE_SIZES.get((src, dst), QUEUE_SIZES['default'])


class FatTreeTopo(Topo):
    def build(self):
        # ── Main hosts ──
        h_src = self.addHost('h_src', ip=HOST_IP['SRC']+'/24', mac=HOST_MAC['SRC'])
        h_dst = self.addHost('h_dst', ip=HOST_IP['DST']+'/24', mac=HOST_MAC['DST'])

        # ── Congestion hosts ──
        h_cg1 = self.addHost('h_cg1', ip='10.0.1.1/24', mac='00:00:00:00:01:01')
        h_cg2 = self.addHost('h_cg2', ip='10.0.1.2/24', mac='00:00:00:00:01:02')
        h_cg3 = self.addHost('h_cg3', ip='10.0.1.3/24', mac='00:00:00:00:01:03')

        # ── Switches ──
        switches = {}
        for name, dpid_int in SWITCH_DPID.items():
            switches[name] = self.addSwitch(
                name.lower(),
                dpid='%016x' % dpid_int,
                protocols='OpenFlow13',
                failMode='secure',
            )

        node_map = {'SRC': h_src, 'DST': h_dst, **switches}

        # ── Main topology links — QUEUE SIZE NHỎ HƠN ──
        for src, dst, delay_ms, bw_mbps in TOPOLOGY_EDGES:
            qs = _get_queue_size(src, dst)
            self.addLink(
                node_map[src], node_map[dst],
                delay=f'{delay_ms}ms',
                bw=bw_mbps,
                loss=0,
                max_queue_size=qs,  # ← THAY ĐỔI: queue nhỏ hơn
            )

        # ── Congestion host links — queue lớn hơn để không bottleneck ──
        self.addLink(h_cg1, switches['E1'], delay='0.5ms', bw=8.0,
                     loss=0, max_queue_size=50)
        self.addLink(h_cg2, switches['E2'], delay='0.5ms', bw=8.0,
                     loss=0, max_queue_size=50)
        self.addLink(h_cg3, switches['A3'], delay='0.5ms', bw=8.0,
                     loss=0, max_queue_size=50)