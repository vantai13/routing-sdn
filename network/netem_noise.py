# network/netem_noise.py
"""
NetemNoiseModel — Giả lập tc netem noise trong Simulator (Fix #3)
==================================================================
VẤN ĐỀ: Distribution Shift
  - Lúc Train: M/M/1 queue model (delay biến thiên theo load)
  - Lúc Test (Mininet): tc netem (delay = base + constant offset)

Hậu quả: Agent học features từ M/M/1 (jitter, trend) nhưng Mininet
cho ra delay phẳng (constant) → các features này = 0 → agent bị
"lạ lẫm" với môi trường thực.

GIẢI PHÁP:
  Thêm NetemNoiseModel vào simulator. Khi mode='netem', delay được
  tính như tc netem:
    delay = base_delay + extra_ms ± jitter_ms

  Điều này cho phép agent học cả 2 loại noise:
  1. M/M/1 queue noise (dynamic, load-dependent)
  2. Netem constant offset noise (static, như Mininet)

  Khi train với cả 2 mode xen kẽ → agent robust hơn với cả 2 môi trường.

CÁCH TÍCH HỢP:
  Trong scenario_config.py, thêm builder 'netem_bottleneck':
    → Giống bottleneck_E nhưng dùng constant delay thay M/M/1
  Trong curriculum, xen kẽ netem scenario để train distribution shift robustness.
"""

import numpy as np


class NetemNoiseModel:
    """
    Mô hình delay giống tc netem để thu hẹp khoảng cách train-test.

    tc netem tạo delay theo:
      delay = base + extra_ms + N(0, jitter_ms)

    Trong đó:
      extra_ms  : hằng số cộng thêm (ví dụ +50ms khi bottleneck)
      jitter_ms : độ lệch chuẩn ngẫu nhiên (thường 5-10% của extra_ms)

    Khác M/M/1:
      M/M/1: delay = base + 1/(μ-λ)  — biến thiên theo LOAD
      Netem: delay = base + extra     — biến thiên theo THỜI GIAN (random)
    """

    def __init__(self, jitter_ratio: float = 0.08):
        """
        Args:
            jitter_ratio: jitter = extra_ms * ratio (mặc định 8%)
        """
        self.jitter_ratio = jitter_ratio

    def compute_delay(self, base_delay: float, extra_ms: float = 0.0) -> float:
        """
        Tính delay kiểu netem.

        Args:
            base_delay: propagation delay cơ bản (ms)
            extra_ms  : delay thêm vào (tc netem 'delay' parameter)

        Returns:
            total delay (ms)
        """
        jitter = extra_ms * self.jitter_ratio
        noise  = np.random.normal(0, jitter) if jitter > 0 else 0
        return max(base_delay, base_delay + extra_ms + noise)

    def compute_loss_rate(self, extra_ms: float,
                          loss_threshold_ms: float = 30.0) -> float:
        """
        Ước tính loss rate khi delay cao.

        Trong Mininet thực: tc netem có thể inject loss riêng.
        Trong simulator: chúng ta model loss tăng khi delay quá cao.

        Args:
            extra_ms          : delay thêm vào (ms)
            loss_threshold_ms : ngưỡng delay để bắt đầu có loss (ms)

        Returns:
            loss rate [0, 1]
        """
        if extra_ms < loss_threshold_ms:
            return 0.0
        # Linear tăng từ 0 → 0.15 khi extra_ms từ threshold đến 200ms
        ratio = (extra_ms - loss_threshold_ms) / (200.0 - loss_threshold_ms)
        return float(np.clip(ratio * 0.15, 0.0, 0.15))


def build_netem_bottleneck_E(link_states: dict) -> dict:
    """
    Scenario giống bottleneck_E NHƯNG dùng netem constant delay.

    Dùng trong training để agent học distribution shift robustness.

    Khác build_bottleneck_E:
      - build_bottleneck_E: M/M/1 → traffic_rate cao → delay biến thiên
      - build_netem_bottleneck_E: constant +50ms như Mininet

    Tại sao cần cả 2?
    Agent cần học nhận ra CÙNG một vấn đề (E1 bị nghẽn) từ 2 dạng signal
    khác nhau. Nếu chỉ train M/M/1, agent học "delay cao AND jitter cao".
    Trong Mininet, delay cao nhưng jitter thấp → agent không nhận ra.
    Train cả 2 → agent học "delay cao" là đủ để tránh.
    """
    netem = NetemNoiseModel(jitter_ratio=0.08)
    rates = {}

    # Chọn ngẫu nhiên edge để bottleneck
    congested_edge = np.random.choice(['E1', 'E2', 'E3'])

    edge_extra_delay = {
        'E1': 50.0,  # ms
        'E2': 50.0,
        'E3': 50.0,
    }
    extra_ms = edge_extra_delay[congested_edge]

    for (src, dst), state in link_states.items():
        # Check nếu link này đi qua edge bị bottleneck
        is_bottleneck_link = (src == congested_edge or dst == congested_edge)

        if is_bottleneck_link:
            # Netem mode: constant + noise
            total_delay = netem.compute_delay(state.base_delay, extra_ms)
            # Convert delay sang traffic_rate tương đương để M/M/1 reproduce
            # delay ≈ base + 1/(μ-λ) → μ-λ ≈ 1/(delay - base)
            queuing = max(0.01, total_delay - state.base_delay)
            rho = queuing / (queuing + state.base_delay)
            rho = min(rho, 0.98)
            rates[(src, dst)] = rho * state.bandwidth
        else:
            # Normal load
            rates[(src, dst)] = state.bandwidth * float(
                np.random.uniform(0.15, 0.35)
            )

    return rates


def build_netem_congestion_top(link_states: dict) -> dict:
    """
    Scenario giống congestion_top nhưng với netem-style delay.
    Hai edge bị +80ms constant delay.
    """
    netem = NetemNoiseModel(jitter_ratio=0.05)
    rates = {}

    n_congested = np.random.choice([1, 2], p=[0.3, 0.7])
    congested_edges = np.random.choice(['E1', 'E2', 'E3'],
                                        size=n_congested, replace=False)

    for (src, dst), state in link_states.items():
        is_congested = any(
            src == e or dst == e for e in congested_edges
        )
        if is_congested:
            extra_ms    = 80.0
            total_delay = netem.compute_delay(state.base_delay, extra_ms)
            queuing = max(0.01, total_delay - state.base_delay)
            rho = queuing / (queuing + state.base_delay)
            rho = min(rho, 0.98)
            rates[(src, dst)] = rho * state.bandwidth
        else:
            rates[(src, dst)] = state.bandwidth * float(
                np.random.uniform(0.15, 0.30)
            )

    return rates


def build_netem_link_failure_EC(link_states: dict) -> dict:
    """
    Scenario link_failure_EC với netem constant delay (+50ms trên E+C nodes).
    """
    netem = NetemNoiseModel(jitter_ratio=0.05)
    rates = {}

    # Chọn 1 EC link để fail
    ec_candidates = [
        ('SRC', 'E1'), ('E1', 'C1'), ('E1', 'C2'),
        ('SRC', 'E2'), ('E2', 'C2'), ('E2', 'C3'),
        ('SRC', 'E3'), ('E3', 'C3'), ('E3', 'C4'),
    ]
    valid = [l for l in ec_candidates if l in link_states]
    failed_link = valid[np.random.choice(len(valid))]

    for (src, dst), state in link_states.items():
        if (src, dst) == failed_link:
            total_delay   = netem.compute_delay(state.base_delay, 200.0)  # +200ms = very bad
            queuing       = max(0.01, total_delay - state.base_delay)
            rho = queuing / (queuing + state.base_delay)
            rho = min(rho, 0.98)
            rates[(src, dst)] = rho * state.bandwidth
        else:
            rates[(src, dst)] = state.bandwidth * float(
                np.random.uniform(0.15, 0.35)
            )

    return rates