# network/scenario_config.py
"""
Scenario configurations v3 — FIX 3: Switch-level congestion modeling.

FIX 3: THAY ĐỔI CHÍNH
=======================
1. build_bottleneck_E(): THÊM congestion trên SRC→E link
   - Cũ: chỉ congested E→C links (E1→C1, E1→C2)
   - Mới: THÊM SRC→E link cũng congested
   - Tại sao? Trong Mininet, iperf stream qua h_cg1→E1 làm switch E1
     bị tải → TẤT CẢ traffic qua E1 bị ảnh hưởng, kể cả SRC→E1
   - Điều này dạy agent: "E1 bị tải = cả nhánh E1 bị ảnh hưởng"

2. build_congestion_top(): Cập nhật tương tự — congested cả SRC→E links

3. Tất cả scenarios model "switch-level congestion":
   - Khi 1 switch bận, KHÔNG CHỈ 1 link mà TẤT CẢ links qua switch đó
     đều bị ảnh hưởng (ở mức độ thấp hơn)
   - Model bằng cách thêm nhẹ congestion trên SRC→congested_edge

REFERENCE:
  Trong Mininet thực tế, khi h_cg1 gửi iperf 5.5M qua E1→C1:
    - E1→C1: utilization ≈ 0.97 (trực tiếp)
    - SRC→E1: utilization ≈ 0.0 (KHÔNG có traffic)
    NHƯNG: switch E1 đang bận xử lý 5.5M → forwarding pipeline chậm
    → packet từ SRC qua E1 bị delay thêm ~2-5ms
    
  Simulation PHẢI model điều này để agent học được rằng
  "đi qua switch bận = delay cao, dù link trực tiếp ít traffic"
"""
import numpy as np


# ── Hằng số ngưỡng ───────────────────────────────────────────
NORMAL_LOAD     = (0.20, 0.40)
CONGESTED_LOAD  = (0.82, 0.93)
SATURATED_LOAD  = (1.30, 1.80)
CROSS_CONGESTED = (0.88, 0.97)
DOWNSTREAM_CONGESTED = (0.70, 0.90)

# FIX 3: Switch-level congestion spillover
# Khi switch bận, ingress links cũng bị delay nhẹ
SWITCH_SPILLOVER = (0.50, 0.70)  # moderate load trên ingress link


def _u(low, high):
    return float(np.random.uniform(low, high))


def build_normal(link_states: dict) -> dict:
    return {
        link: state.bandwidth * _u(*NORMAL_LOAD)
        for link, state in link_states.items()
    }


def build_bottleneck_E(link_states: dict) -> dict:
    """
    FIX 3: Tắc nghẽn 1 nhánh Edge — kèm switch-level spillover.
    
    THAY ĐỔI:
    - Cũ: chỉ congested E→C links
    - Mới: THÊM SRC→E link cũng bị moderate congestion (spillover)
    
    Điều này model hiện tượng Mininet: khi h_cg1 iperf qua E1,
    switch E1 bận → mọi traffic qua E1 đều chậm hơn.
    """
    rates = build_normal(link_states)
    congested_edge = np.random.choice(['E1', 'E2', 'E3'])

    edge_links = {
        'E1': [('E1','C1'), ('E1','C2'), ('C1','A1')],
        'E2': [('E2','C1'), ('E2','C2'), ('E2','C3'), ('C2','A2')],
        'E3': [('E3','C3'), ('E3','C4'), ('C4','A3')],
    }
    
    # FIX 3: Ingress links bị spillover
    ingress_links = {
        'E1': [('SRC','E1')],
        'E2': [('SRC','E2')],
        'E3': [('SRC','E3')],
    }
    
    cross_links = [('C1','C2'),('C2','C3'),('C3','C4'),('C1','C3'),('C2','C4')]

    # Congested outgoing links (giữ nguyên)
    for link in edge_links[congested_edge]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*CONGESTED_LOAD)
    
    # FIX 3: Spillover trên ingress links
    for link in ingress_links[congested_edge]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*SWITCH_SPILLOVER)
    
    for link in cross_links:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*CROSS_CONGESTED)

    return rates


def build_congestion_top(link_states: dict) -> dict:
    """
    FIX 3: Multi-edge congestion + switch spillover + cross-link congestion.
    """
    rates = build_normal(link_states)
    
    n_congested = np.random.choice([1, 2], p=[0.3, 0.7])
    congested_edges = list(np.random.choice(['E1', 'E2', 'E3'],
                                             size=n_congested, replace=False))

    entry_links = {
        'E1': [('E1','C1'), ('E1','C2')],
        'E2': [('E2','C1'), ('E2','C2'), ('E2','C3')],
        'E3': [('E3','C3'), ('E3','C4')],
    }
    
    ingress_links = {
        'E1': [('SRC','E1')],
        'E2': [('SRC','E2')],
        'E3': [('SRC','E3')],
    }
    
    # Congested outgoing links
    for edge in congested_edges:
        for link in entry_links[edge]:
            if link in link_states:
                rates[link] = link_states[link].bandwidth * _u(*CROSS_CONGESTED)
        # FIX 3: Spillover trên ingress
        for link in ingress_links[edge]:
            if link in link_states:
                rates[link] = link_states[link].bandwidth * _u(*SWITCH_SPILLOVER)

    # Cross-link congestion (giữ nguyên từ v2)
    all_cross_links = [
        ('C1', 'C2'), ('C2', 'C3'), ('C3', 'C4'),
        ('C1', 'C3'), ('C2', 'C4'),
    ]
    all_downstream = [
        ('C1', 'A1'), ('C2', 'A1'), ('C2', 'A2'),
        ('C3', 'A2'), ('C3', 'A3'), ('C4', 'A3'),
    ]
    
    n_cross = np.random.randint(1, min(4, len(all_cross_links) + 1))
    congested_cross = list(np.random.choice(
        len(all_cross_links), size=n_cross, replace=False
    ))
    for idx in congested_cross:
        link = all_cross_links[idx]
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*DOWNSTREAM_CONGESTED)
    
    n_down = np.random.randint(1, min(3, len(all_downstream) + 1))
    congested_down = list(np.random.choice(
        len(all_downstream), size=n_down, replace=False
    ))
    for idx in congested_down:
        link = all_downstream[idx]
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*DOWNSTREAM_CONGESTED)

    return rates


def build_congestion_crosslink(link_states: dict) -> dict:
    """
    Congestion chủ yếu trên cross-links C→C.
    FIX 3: Thêm nhẹ spillover trên edges có cross-link congested.
    """
    rates = {}
    
    # Edge links: moderate load + random spillover
    edge_links = [
        ('SRC','E1'), ('SRC','E2'), ('SRC','E3'),
        ('E1','C1'), ('E1','C2'),
        ('E2','C1'), ('E2','C2'), ('E2','C3'),
        ('E3','C3'), ('E3','C4'),
    ]
    for link in edge_links:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(0.40, 0.60)
    
    # Cross-links: random 2-4 bị congested
    all_cross = [
        ('C1','C2'), ('C2','C3'), ('C3','C4'),
        ('C1','C3'), ('C2','C4'),
    ]
    n_cong = np.random.randint(2, min(5, len(all_cross) + 1))
    cong_indices = np.random.choice(len(all_cross), size=n_cong, replace=False)
    
    for i, link in enumerate(all_cross):
        if link in link_states:
            if i in cong_indices:
                rates[link] = link_states[link].bandwidth * _u(0.75, 0.95)
            else:
                rates[link] = link_states[link].bandwidth * _u(0.20, 0.40)
    
    # Downstream
    all_down = [
        ('C1','A1'), ('C2','A1'), ('C2','A2'),
        ('C3','A2'), ('C3','A3'), ('C4','A3'),
    ]
    n_down = np.random.randint(1, min(4, len(all_down) + 1))
    down_indices = np.random.choice(len(all_down), size=n_down, replace=False)
    
    for i, link in enumerate(all_down):
        if link in link_states:
            if i in down_indices:
                rates[link] = link_states[link].bandwidth * _u(0.70, 0.88)
            else:
                rates[link] = link_states[link].bandwidth * _u(0.20, 0.35)
    
    agg_dst = [('A1','DST'), ('A2','DST'), ('A3','DST')]
    for link in agg_dst:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(0.20, 0.40)
    
    for link, state in link_states.items():
        if link not in rates:
            rates[link] = state.bandwidth * _u(0.20, 0.40)
    
    return rates


def build_link_failure_EC(link_states: dict) -> dict:
    """Link failure tầng Edge→Core."""
    rates = build_normal(link_states)
    candidates = [
        ('SRC','E1'), ('E1','C1'), ('E1','C2'),
        ('SRC','E2'), ('E2','C2'), ('E2','C3'),
        ('SRC','E3'), ('E3','C3'), ('E3','C4'),
    ]
    valid = [l for l in candidates if l in link_states]
    if valid:
        chosen = valid[np.random.choice(len(valid))]
        rates[chosen] = link_states[chosen].bandwidth * _u(*SATURATED_LOAD)
        
        # FIX 3: Nếu link failure trên E→C, cũng spillover trên SRC→E
        src_node = chosen[0]
        if src_node in ['E1', 'E2', 'E3']:
            ingress = ('SRC', src_node)
            if ingress in link_states:
                rates[ingress] = link_states[ingress].bandwidth * _u(*SWITCH_SPILLOVER)
    return rates


def build_high_load(link_states: dict) -> dict:
    """Toàn mạng tải vừa, 1 nhánh hot + spillover."""
    rates = {
        link: state.bandwidth * _u(0.50, 0.65)
        for link, state in link_states.items()
    }
    hot_edge = np.random.choice(['E1', 'E2', 'E3'])
    hot_links = {
        'E1': [('E1','C1'), ('E1','C2'), ('C1','A1')],
        'E2': [('E2','C2'), ('E2','C3'), ('C2','A2')],
        'E3': [('E3','C3'), ('E3','C4'), ('C4','A3')],
    }
    for link in hot_links[hot_edge]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * _u(*CONGESTED_LOAD)
    
    # FIX 3: Spillover
    ingress = ('SRC', hot_edge)
    if ingress in link_states:
        rates[ingress] = link_states[ingress].bandwidth * _u(*SWITCH_SPILLOVER)
    
    return rates


def build_multi_failure(link_states: dict) -> dict:
    rates = build_normal(link_states)
    all_links = list(link_states.keys())
    if len(all_links) >= 2:
        idxs = np.random.choice(len(all_links), size=2, replace=False)
        for idx in idxs:
            link = all_links[idx]
            rates[link] = link_states[link].bandwidth * _u(*SATURATED_LOAD)
    return rates


def build_bursty_traffic(link_states: dict) -> dict:
    rates = {}
    for link, state in link_states.items():
        if np.random.random() < 0.30:
            rates[link] = state.bandwidth * _u(0.80, 0.95)
        else:
            rates[link] = state.bandwidth * _u(0.10, 0.25)
    return rates


# ═══════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════

SCENARIO_BUILDERS = {
    'normal'               : build_normal,
    'bottleneck_E'         : build_bottleneck_E,
    'congestion_top'       : build_congestion_top,
    'congestion_crosslink' : build_congestion_crosslink,
    'link_failure_EC'      : build_link_failure_EC,
    'high_load'            : build_high_load,
    'multi_failure'        : build_multi_failure,
    'bursty_traffic'       : build_bursty_traffic,
}

RANDOM_WEIGHTS = {
    'normal'               : 0.12,
    'bottleneck_E'         : 0.13,
    'congestion_top'       : 0.13,
    'congestion_crosslink' : 0.08,
    'link_failure_EC'      : 0.13,
    'high_load'            : 0.06,
    'multi_failure'        : 0.05,
    'bursty_traffic'       : 0.06,
    'netem_bottleneck_E'   : 0.08,
    'netem_congestion_top' : 0.06,
    'netem_link_failure_EC': 0.05,
}


# ═══════════════════════════════════════════════════════════════
# Import netem scenarios
# ═══════════════════════════════════════════════════════════════

from network.netem_noise import (
    build_netem_bottleneck_E,
    build_netem_congestion_top,
    build_netem_link_failure_EC,
)

SCENARIO_BUILDERS['netem_bottleneck_E']    = build_netem_bottleneck_E
SCENARIO_BUILDERS['netem_congestion_top']  = build_netem_congestion_top
SCENARIO_BUILDERS['netem_link_failure_EC'] = build_netem_link_failure_EC

# Normalize weights
_total = sum(RANDOM_WEIGHTS.values())
RANDOM_WEIGHTS = {k: v / _total for k, v in RANDOM_WEIGHTS.items()}

# ═══════════════════════════════════════════════════════════════
# EVAL SCENARIOS — Deterministic, match Mininet setup exactly
# ═══════════════════════════════════════════════════════════════

def build_bottleneck_E_eval(link_states: dict) -> dict:
    """
    E1 branch LUÔN bị congest — giống Mininet bottleneck_E.
    OSPF dùng base_delay tĩnh → luôn chọn E1→C1→A1 (congested).
    DQN thấy utilization cao → nên tránh sang E2 hoặc E3.
    5.5M iperf trên 6Mbps link = 92% util → rho=0.92 → queuing delay ~35ms.
    """
    rates = {link: state.bandwidth * 0.28 for link, state in link_states.items()}

    # E1 outgoing links: near-saturation (Mininet: 5.5M trên 6Mbps)
    for link in [('E1', 'C1'), ('E1', 'C2')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.92

    # SRC→E1: switch E1 bận → ingress cũng bị ảnh hưởng
    if ('SRC', 'E1') in link_states:
        rates[('SRC', 'E1')] = link_states[('SRC', 'E1')].bandwidth * 0.68

    # Cross-links cũng congested (background traffic spillover)
    for link in [('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.82

    return rates


def build_congestion_top_eval(link_states: dict) -> dict:
    """
    E1 VÀ E2 đều bị congest — giống Mininet congestion_top.
    OSPF chọn E1→C1 (shortest base_delay) → bị congested.
    DQN nên chọn E3 (free path).
    """
    rates = {link: state.bandwidth * 0.28 for link, state in link_states.items()}

    # E1 + E2 outgoing: bị congest bởi 2 iperf streams
    for link in [('E1', 'C1'), ('E1', 'C2'), ('E2', 'C1'), ('E2', 'C2'), ('E2', 'C3')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.88

    # Ingress links affected (switch-level load)
    for link in [('SRC', 'E1'), ('SRC', 'E2')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.62

    return rates


def build_link_failure_EC_eval(link_states: dict) -> dict:
    """
    E1→C1 near-failure — giống Mininet link_failure_EC.
    OSPF vẫn chọn E1→C1 (shortest static) → delay 30ms+.
    DQN nên phát hiện và chọn E2 hoặc E3.
    rho=1.5 → delay = base * 8 (capped) = severe congestion.
    """
    rates = {link: state.bandwidth * 0.28 for link, state in link_states.items()}

    # E1→C1: overloaded (1.5x capacity → rho>1 → max queuing delay)
    if ('E1', 'C1') in link_states:
        rates[('E1', 'C1')] = link_states[('E1', 'C1')].bandwidth * 1.50

    # SRC→E1: switch E1 bị tải nặng
    if ('SRC', 'E1') in link_states:
        rates[('SRC', 'E1')] = link_states[('SRC', 'E1')].bandwidth * 0.70

    return rates


def build_high_load_eval(link_states: dict) -> dict:
    """
    Moderate load toàn mạng, E1 là hot spot.
    Giống Mininet high_load: congestion streams qua E1 + E2.
    """
    # Moderate background everywhere
    rates = {link: state.bandwidth * 0.55 for link, state in link_states.items()}

    # E1 hot spot
    for link in [('E1', 'C1'), ('E1', 'C2')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.78

    # E2 moderate congestion
    for link in [('E2', 'C3'), ('E2', 'C2')]:
        if link in link_states:
            rates[link] = link_states[link].bandwidth * 0.72

    # Switch spillover
    if ('SRC', 'E1') in link_states:
        rates[('SRC', 'E1')] = link_states[('SRC', 'E1')].bandwidth * 0.65

    return rates


# Đăng ký eval scenarios
SCENARIO_BUILDERS['bottleneck_E_eval']    = build_bottleneck_E_eval
SCENARIO_BUILDERS['congestion_top_eval']  = build_congestion_top_eval
SCENARIO_BUILDERS['link_failure_EC_eval'] = build_link_failure_EC_eval
SCENARIO_BUILDERS['high_load_eval']       = build_high_load_eval

# Map training scenario → eval scenario tương ứng
EVAL_SCENARIO_MAP = {
    'bottleneck_E'   : 'bottleneck_E_eval',
    'congestion_top' : 'congestion_top_eval',
    'link_failure_EC': 'link_failure_EC_eval',
    'high_load'      : 'high_load_eval',
    'normal'         : 'normal',
}