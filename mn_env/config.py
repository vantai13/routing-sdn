# mn_env/config.py
"""
APPROACH D: Pure iperf congestion + host-side netem.

THAY ĐỔI CHÍNH SO VỚI APPROACH C:
====================================
1. BỎ netem_delays trên SWITCH interfaces (OVS bypass chúng)
2. THÊM host_netem: inject netem trên CONGESTION HOST interfaces
   (h_cg1-eth0, h_cg2-eth0) — tc hoạt động 100% trên host namespace
3. TĂNG bandwidth iperf congestion lên 5.0-5.5M (gần saturation 6Mbps)
   → queue buildup THẬT → ICMP bị delay THẬT
4. Giữ netem_delays cho backward compat nhưng ScenarioInjector v4
   sẽ tự động chuyển sang inject trên host

TẠI SAO APPROACH D TỐT HƠN:
  - Approach C: tc netem trên switch → OVS bypass → delay = 0ms thực tế
  - Approach D: tc netem trên host + iperf saturation → delay THẬT, measurable
  - Cách này cũng phù hợp với methodology trong papers SDN-RL:
    "iperf streams to create real congestion" (Stampa 2017, Lin 2019)

CONGESTION BANDWIDTH DESIGN:
  Link E→C = 6Mbps. Để tạo congestion measurable:
  - 5.0M = 83% utilization → queue bắt đầu buildup (queue 15 pkts)
  - 5.5M = 92% utilization → queue thường xuyên đầy → ICMP bị delay
  - Với queue_size=15: max_queuing ≈ 15 × 1500B × 8 / 6Mbps = 30ms
  - Background iperf 1M thêm vào → tổng ~100% → queue overflow → loss
"""

# ─────────────────────────────────────────────────────────────
# SWITCH IDENTITY
# ─────────────────────────────────────────────────────────────

SWITCH_DPID = {
    'E1': 1, 'E2': 2, 'E3': 3,
    'C1': 4, 'C2': 5, 'C3': 6, 'C4': 7,
    'A1': 8, 'A2': 9, 'A3': 10,
}
DPID_TO_NAME = {v: k for k, v in SWITCH_DPID.items()}

NODE_INDEX = {
    'SRC': 0, 'E1': 1,  'E2': 2,  'E3': 3,
    'C1':  4, 'C2': 5,  'C3': 6,  'C4': 7,
    'A1':  8, 'A2': 9,  'A3': 10, 'DST': 11,
}

HOST_IP  = {'SRC': '10.0.0.1', 'DST': '10.0.0.2'}
HOST_MAC = {'SRC': '00:00:00:00:00:01', 'DST': '00:00:00:00:00:02'}

# ── Congestion hosts ──
CG_HOSTS = {
    'h_cg1': {'ip': '10.0.1.1', 'mac': '00:00:00:00:01:01', 'switch': 'E1'},
    'h_cg2': {'ip': '10.0.1.2', 'mac': '00:00:00:00:01:02', 'switch': 'E2'},
    'h_cg3': {'ip': '10.0.1.3', 'mac': '00:00:00:00:01:03', 'switch': 'A3'},
}

# ─────────────────────────────────────────────────────────────
# TOPOLOGY EDGES  [from, to, delay_ms, bw_mbps]
# ─────────────────────────────────────────────────────────────

TOPOLOGY_EDGES = [
    ('SRC', 'E1',  2.0,  8.0),
    ('SRC', 'E2',  2.5,  8.0),
    ('SRC', 'E3',  3.0,  8.0),
    ('E1',  'C1',  3.0,  6.0),
    ('E1',  'C2',  4.0,  6.0),
    ('E2',  'C1',  4.0,  6.0),
    ('E2',  'C2',  3.0,  6.0),
    ('E2',  'C3',  4.0,  6.0),
    ('E3',  'C3',  3.0,  6.0),
    ('E3',  'C4',  4.0,  6.0),
    ('C1',  'C2',  1.0,  4.0),
    ('C2',  'C3',  1.0,  4.0),
    ('C3',  'C4',  1.0,  4.0),
    ('C1',  'C3',  2.0,  4.0),
    ('C2',  'C4',  2.0,  4.0),
    ('C1',  'A1',  2.0,  6.0),
    ('C2',  'A1',  3.0,  6.0),
    ('C2',  'A2',  2.0,  6.0),
    ('C3',  'A2',  2.0,  6.0),
    ('C3',  'A3',  3.0,  6.0),
    ('C4',  'A3',  2.0,  6.0),
    ('A1',  'DST', 1.5,  8.0),
    ('A2',  'DST', 1.5,  8.0),
    ('A3',  'DST', 1.5,  8.0),
]

# ─────────────────────────────────────────────────────────────
# VALID PATHS
# ─────────────────────────────────────────────────────────────

VALID_PATHS = [
    ['SRC', 'E1', 'C1', 'A1', 'DST'],   # base_delay = 8.5ms
    ['SRC', 'E1', 'C2', 'A1', 'DST'],   # base_delay = 10.5ms
    ['SRC', 'E1', 'C2', 'A2', 'DST'],   # base_delay = 9.5ms
    ['SRC', 'E2', 'C1', 'A1', 'DST'],   # base_delay = 10.0ms
    ['SRC', 'E2', 'C2', 'A1', 'DST'],   # base_delay = 10.5ms
    ['SRC', 'E2', 'C2', 'A2', 'DST'],   # base_delay = 9.0ms
    ['SRC', 'E2', 'C3', 'A2', 'DST'],   # base_delay = 10.0ms
    ['SRC', 'E2', 'C3', 'A3', 'DST'],   # base_delay = 11.0ms
    ['SRC', 'E3', 'C3', 'A2', 'DST'],   # base_delay = 9.5ms
    ['SRC', 'E3', 'C3', 'A3', 'DST'],   # base_delay = 10.5ms
    ['SRC', 'E3', 'C4', 'A3', 'DST'],   # base_delay = 10.5ms
]

def get_path_base_delay(path: list) -> float:
    edge_map = {(s, d): delay for s, d, delay, _ in TOPOLOGY_EDGES}
    total = 0.0
    for i in range(len(path) - 1):
        d = edge_map.get((path[i], path[i+1]))
        if d is None:
            return -1.0
        total += d
    return total

# ─────────────────────────────────────────────────────────────
# RYU
# ─────────────────────────────────────────────────────────────

RYU_HOST     = '127.0.0.1'
RYU_OF_PORT  = 6633
RYU_API_PORT = 8080
RYU_BASE_URL = f'http://{RYU_HOST}:{RYU_API_PORT}'

# ─────────────────────────────────────────────────────────────
# MEASUREMENT
# ─────────────────────────────────────────────────────────────

PING_COUNT       = 10
PING_WARMUP      = 5
PING_TIMEOUT_S   = 2
PING_INTERVAL_S  = 0.1
FLOW_WAIT_S      = 3.0
MIN_LINKS_KNOWN  = 36

# ─────────────────────────────────────────────────────────────
# SCENARIOS — APPROACH D: host-side netem + high-bandwidth iperf
# ─────────────────────────────────────────────────────────────
#
# THAY ĐỔI QUAN TRỌNG:
#   1. netem_delays: GIỮ cho backward compat, nhưng ScenarioInjector v4
#      sẽ TỰ ĐỘNG chuyển sang inject trên congestion host interface
#   2. host_netem: MỚI — inject netem trực tiếp trên host interface
#   3. congestion_flows bandwidth: TĂNG lên 5.0-5.5M (gần saturation)
#      để tạo queue buildup THẬT trên OVS
#
# DELAY CALCULATION (Approach D):
#   Path qua E1→C1→A1→DST khi có congestion:
#     base_delay: 2.0 + 3.0 + 2.0 + 1.5 = 8.5ms
#     h_cg1 netem: +10ms trên h_cg1 outgoing traffic
#     iperf 5.5M trên link 6Mbps = 92% util → queue 15 pkts
#     queue_delay: ~10-20ms (queue buildup thật)
#     Total: ~28-38ms
#
#   Path qua E3→C3→A2→DST (free):
#     base_delay: 3.0 + 3.0 + 2.0 + 1.5 = 9.5ms
#     Không có congestion → stays ~9.5ms
#
#   Expected difference: ~20-30ms — EASILY measurable

SCENARIOS = {
    'normal': {
        'description': 'Baseline — no congestion, no netem',
        'netem_delays': {},
        'host_netem': {},
        'congestion_flows': [],
        'sim_equivalent': 'normal',
    },

    'bottleneck_E': {
        'description': 'E1 nhánh bị congested: host netem + 5.5M iperf saturation',
        # netem_delays giữ cho backward compat — ScenarioInjector v4 tự chuyển
        'netem_delays': {
            'E1': {
                'C1': {'delay_ms': 15, 'loss_pct': 2},
                'C2': {'delay_ms': 10, 'loss_pct': 1},
            },
        },
        # MỚI: inject netem trên congestion HOST interface
        'host_netem': {
            'h_cg1': {'delay_ms': 10, 'loss_pct': 1},
        },
        'congestion_flows': [
            {
                'src_host': 'h_cg1',
                'dst_host': 'h_cg3',
                'path': ['h_cg1', 'E1', 'C1', 'C3', 'A3', 'h_cg3'],
                'bandwidth': '5.5M',    # 92% of 6Mbps E→C link → queue buildup
                'udp_port': 5010,
            },
        ],
        'sim_equivalent': 'bottleneck_E',
    },

    'congestion_top': {
        'description': 'E1 và E2 congested: host netem + iperf saturation cả hai',
        'netem_delays': {
            'E1': {
                'C1': {'delay_ms': 12, 'loss_pct': 1},
            },
            'E2': {
                'C2': {'delay_ms': 12, 'loss_pct': 1},
            },
        },
        'host_netem': {
            'h_cg1': {'delay_ms': 8, 'loss_pct': 1},
            'h_cg2': {'delay_ms': 8, 'loss_pct': 1},
        },
        'congestion_flows': [
            {
                'src_host': 'h_cg1',
                'dst_host': 'h_cg3',
                'path': ['h_cg1', 'E1', 'C1', 'C3', 'A3', 'h_cg3'],
                'bandwidth': '5.0M',    # 83% E→C
                'udp_port': 5010,
            },
            {
                'src_host': 'h_cg2',
                'dst_host': 'h_cg3',
                'path': ['h_cg2', 'E2', 'C2', 'C4', 'A3', 'h_cg3'],
                'bandwidth': '5.0M',    # 83% E→C
                'udp_port': 5011,
            },
        ],
        'sim_equivalent': 'congestion_top',
    },

    'link_failure_EC': {
        'description': 'E1→C1 severe: host netem +30ms + 10% loss + 5.5M iperf',
        'netem_delays': {
            'E1': {
                'C1': {'delay_ms': 40, 'loss_pct': 15},
            },
        },
        'host_netem': {
            'h_cg1': {'delay_ms': 30, 'loss_pct': 10},
        },
        'congestion_flows': [
            {
                'src_host': 'h_cg1',
                'dst_host': 'h_cg3',
                'path': ['h_cg1', 'E1', 'C1', 'C3', 'A3', 'h_cg3'],
                'bandwidth': '5.5M',    # near saturation
                'udp_port': 5010,
            },
        ],
        'sim_equivalent': 'link_failure_EC',
    },

    'high_load': {
        'description': 'Moderate load on E1+E2: host netem + iperf both',
        'netem_delays': {
            'E1': {
                'C1': {'delay_ms': 8, 'loss_pct': 0},
            },
            'E2': {
                'C3': {'delay_ms': 8, 'loss_pct': 0},
            },
        },
        'host_netem': {
            'h_cg1': {'delay_ms': 5, 'loss_pct': 0},
            'h_cg2': {'delay_ms': 5, 'loss_pct': 0},
        },
        'congestion_flows': [
            {
                'src_host': 'h_cg1',
                'dst_host': 'h_cg3',
                'path': ['h_cg1', 'E1', 'C1', 'C3', 'A3', 'h_cg3'],
                'bandwidth': '4.5M',   # 75% — moderate
                'udp_port': 5010,
            },
            {
                'src_host': 'h_cg2',
                'dst_host': 'h_cg3',
                'path': ['h_cg2', 'E2', 'C3', 'A3', 'h_cg3'],
                'bandwidth': '4.5M',
                'udp_port': 5011,
            },
        ],
        'sim_equivalent': 'high_load',
    },
}


# Validate
def _validate():
    dpids = list(SWITCH_DPID.values())
    assert len(dpids) == len(set(dpids)), "DPID trùng!"
    edge_set = {(s, d) for s, d, _, _ in TOPOLOGY_EDGES}
    for p in VALID_PATHS:
        for i in range(len(p)-1):
            assert (p[i], p[i+1]) in edge_set, f"Path {p} có edge không tồn tại!"

_validate()