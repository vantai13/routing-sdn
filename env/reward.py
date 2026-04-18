# env/reward.py
"""
RewardCalculator v4 — Fix 3: Progressive hop penalty.

THAY ĐỔI SO VỚI v3:
=====================
1. HOP_PENALTY tăng: -0.08 → -0.12
   - Mỗi hop tốn nhiều hơn → agent thận trọng khi thêm hop
   - 4-hop total: -0.48 (cũ -0.32)
   - 5-hop total: -0.60 (cũ -0.40) 
   - Chênh lệch: 0.12 (cũ 0.08) → gradient rõ hơn

2. Arrived hop bonus:
   - 4-hop (optimal): +2.0 full bonus (giữ nguyên)
   - 5-hop: 0 bonus (cũ: +1.0) → không khuyến khích path dài
   - 6+ hop: -1.5 penalty (cũ: 0) → phạt nặng path quá dài

3. Kết quả: tổng reward cho path arrived:
   - 4-hop: base(5) + delay(~2.5) + loss(2) + hop(2.0) = ~11.5
   - 5-hop: base(5) + delay(~1.5) + loss(2) + hop(0.0) = ~8.5
   - 6-hop: base(5) + delay(~0.5) + loss(2) + hop(-1.5) = ~6.0
   
   Chênh lệch 4-hop vs 5-hop: ~3.0 reward → Q-value gap rõ ràng
   Agent sẽ CHỌN path 5-hop CHỈ KHI path 4-hop có delay/loss tệ hơn
   ít nhất 3.0 reward units ≈ 15ms delay + loss
"""

import numpy as np


class RewardCalculator:
    """
    Multi-objective QoS reward v4: Delay + Loss + Progress.
    Fix 3: Progressive hop penalty.
    """

    def __init__(self, config: dict):
        env_cfg  = config['environment']
        norm_cfg = config['normalization']

        self.max_delay        = norm_cfg['max_delay_ms']
        self.max_steps        = env_cfg['max_steps_per_episode']
        self.acceptable_delay = norm_cfg.get('acceptable_delay_ms', 12.0)
        self.delay_budget     = norm_cfg.get('delay_budget_ms', 30.0)

        # ── Special event rewards ─────────────────────────────────
        self.LOOP_PENALTY    = -10.0
        self.TIMEOUT_PENALTY =  -8.0

        # ── Arrived bonus structure ───────────────────────────────
        self.ARRIVED_BASE      = 5.0
        self.ARRIVED_DELAY_MAX = 3.0
        self.ARRIVED_LOSS_MAX  = 2.0
        self.ARRIVED_HOP_MAX   = 2.0

        # ── FIX 3: Hop penalty tăng ──────────────────────────────
        self.HOP_PENALTY = -0.12       # cũ: -0.08, mới: -0.12

        # ── BW-aware coefficient (MỚI) ──────────────────────────────
        # Tại sao nhỏ (0.10)?
        # BW term chỉ là "secondary signal" — delay vẫn là mục tiêu chính
        # Nếu quá lớn → agent sacrifice delay để optimize utilization
        # 0.10-0.15 là sweet spot: enough để paper defensible, không destabilize
        self.bw_coef            = 0.10   # per-step BW weight
        self.ARRIVED_BW_MAX     = 1.0    # BW bonus khi arrived (smaller than hop bonus)
        self.BW_THRESHOLD_LOW   = 0.50   # util < 50% → full bonus
        self.BW_THRESHOLD_HIGH  = 0.85   # util > 85% → no bonus (đã có loss penalty)

        # ── Phase transition point ────────────────────────────────
        self.PHASE_TRANSITION = 0.40

        # ── Phase 1 weights (0% - 40%): focus progress ────────────
        self.w1_delay    = 0.15
        self.w1_loss     = 0.05
        self.w1_progress = 0.80

        # ── Phase 2 weights (40% - 100%): focus quality ───────────
        self.w2_delay    = 0.50
        self.w2_loss     = 0.30
        self.w2_progress = 0.20

    # ══════════════════════════════════════════════════════════════
    # Weight selection (giữ nguyên)
    # ══════════════════════════════════════════════════════════════

    def _get_weights(self, p: float) -> tuple:
        p = float(np.clip(p, 0.0, 1.0))

        if p < 0.35:
            return self.w1_delay, self.w1_loss, self.w1_progress
        elif p > 0.45:
            return self.w2_delay, self.w2_loss, self.w2_progress
        else:
            t = (p - 0.35) / 0.10
            w_d = self.w1_delay    + t * (self.w2_delay    - self.w1_delay)
            w_l = self.w1_loss     + t * (self.w2_loss     - self.w1_loss)
            w_p = self.w1_progress + t * (self.w2_progress - self.w1_progress)
            total = w_d + w_l + w_p
            return w_d/total, w_l/total, w_p/total

    # ══════════════════════════════════════════════════════════════
    # Component reward functions (giữ nguyên)
    # ══════════════════════════════════════════════════════════════

    def _r_delay(self, link_delay: float) -> float:
        norm_d = link_delay / self.max_delay
        r = -float(np.clip(norm_d, 0.0, 1.0))

        threshold = self.acceptable_delay / self.max_delay
        if norm_d > threshold:
            excess = (norm_d - threshold) / (1.0 - threshold + 1e-6)
            r -= excess * excess * 0.5

        return float(np.clip(r, -1.5, 0.0))

    def _r_loss(self, loss_rate: float) -> float:
        if loss_rate <= 0.005:
            return 0.0
        
        if loss_rate > 0.15:
            return -1.0
        
        penalty = np.expm1(10.0 * loss_rate) / np.expm1(1.5)
        return -float(np.clip(penalty, 0.0, 1.0))

    def _r_progress(self, prev_dist: float, curr_dist: float) -> float:
        if prev_dist == float('inf') or curr_dist == float('inf'):
            return 0.0
        progress = (prev_dist - curr_dist) / self.max_delay
        return float(np.clip(progress, -1.0, 1.0))

    def _r_queue(self, queue: float) -> float:
        if queue > 0.7:
            excess = (queue - 0.7) / 0.3
            return -(queue + excess * excess * 1.5)
        return -queue

    def _r_bandwidth(self, link_utilization: float) -> float:
        """
        Per-step bandwidth-awareness reward.

        Mục tiêu: khuyến khích agent chọn link ít congested → available BW cao.

        Tại sao không dùng avail_bw_mbps trực tiếp?
        avail_bw phụ thuộc hardware (6Mbps vs 100Mbps) → không normalized.
        Utilization [0,1] đồng nhất trên mọi link → fair comparison.

        Formula: reward dương khi util thấp, âm khi util cao.
        Neutral point ở 50% util:
          util=0.0  → r = +0.5  (link rảnh hoàn toàn)
          util=0.5  → r =  0.0  (neutral)
          util=0.85 → r = -0.35 (gần congested)
          util=1.0  → r = -0.5  (saturated)

        Args:
            link_utilization: [0, 1] — current link utilization

        Returns:
            float in [-0.5, +0.5]
        """
        util = float(np.clip(link_utilization, 0.0, 1.0))
        return float(np.clip(0.5 - util, -0.5, 0.5))

    # ══════════════════════════════════════════════════════════════
    # Main compute function — FIX 3: Progressive hop penalty
    # ══════════════════════════════════════════════════════════════

    def compute(
        self,
        link_delay       : float,
        link_loss_rate   : float = 0.0,
        link_jitter      : float = 0.0,
        next_queue       : float = 0.0,
        arrived          : bool  = False,
        loop             : bool  = False,
        timeout          : bool  = False,
        total_delay      : float = 0.0,
        total_loss_rate  : float = 0.0,
        n_hops           : int   = 0,
        prev_dist_to_dst : float = 0.0,
        curr_dist_to_dst : float = 0.0,
        episode_progress : float = 0.5,
        delay_budget     : float = None,
        link_utilization : float = 0.0,   # MỚI — current link utilization [0,1]
        avg_path_util    : float = 0.0,   # MỚI — avg utilization trên path đã đi
    ) -> float:

        if delay_budget is None:
            delay_budget = self.delay_budget

        # ── Special events ────────────────────────────────────────
        if loop:
            return self.LOOP_PENALTY
        if timeout:
            return self.TIMEOUT_PENALTY

        # ── Arrived: quality-based bonus ──────────────────────────
        if arrived:
            reward = self.ARRIVED_BASE  # = 5.0

            # Delay bonus
            min_possible = self.acceptable_delay * 0.7
            max_tolerable = delay_budget
            delay_ratio = (total_delay - min_possible) / (max_tolerable - min_possible + 1e-6)
            delay_ratio = float(np.clip(delay_ratio, 0.0, 1.0))
            delay_bonus = self.ARRIVED_DELAY_MAX * (1.0 - delay_ratio)
            reward += max(0.0, delay_bonus)

            # Loss bonus
            if total_loss_rate <= 0.005:
                reward += self.ARRIVED_LOSS_MAX
            else:
                loss_penalty = min(total_loss_rate * 20, 1.0)
                reward += self.ARRIVED_LOSS_MAX * (1.0 - loss_penalty)

            # ═══ FIX 3: Hop efficiency — MẠNH hơn ═══
            min_hops = 4  # SRC→E→C→A→DST
            if n_hops <= min_hops:
                reward += self.ARRIVED_HOP_MAX          # +2.0 full bonus
            elif n_hops == min_hops + 1:
                # CŨ: +1.0 (50% bonus) → MỚI: 0 (không thưởng)
                # Path 5-hop chỉ "chấp nhận", không khuyến khích
                reward += 0.0
            else:
                # CŨ: 0 (không bonus) → MỚI: -1.5 (penalty)
                # Path 6+ hops là sai → phạt mạnh
                reward -= 1.5

            # ═══ BW efficiency bonus (MỚI) ══════════════════════════════
            # Khi arrived, thưởng nếu path đã chọn đường ít congested
            # avg_path_util = trung bình utilization trên các link đã đi
            # Tại sao thêm ở arrived?
            # Per-step BW reward (bên dưới) đã hướng dẫn chọn link tốt.
            # Arrived bonus là "confirmation" — agent được thưởng thêm nếu
            # cả hành trình đi qua đường low-utilization.
            #
            # Design: tuyến tính từ 0 đến ARRIVED_BW_MAX
            # util <= BW_THRESHOLD_LOW (0.5)  → full bonus = 1.0
            # util in [0.5, 0.85]             → linear decay
            # util >= BW_THRESHOLD_HIGH (0.85) → 0 (đã bị loss penalty cover)
            if avg_path_util <= self.BW_THRESHOLD_LOW:
                bw_bonus = self.ARRIVED_BW_MAX
            elif avg_path_util < self.BW_THRESHOLD_HIGH:
                ratio = (avg_path_util - self.BW_THRESHOLD_LOW) / \
                        (self.BW_THRESHOLD_HIGH - self.BW_THRESHOLD_LOW)
                bw_bonus = self.ARRIVED_BW_MAX * (1.0 - ratio)
            else:
                bw_bonus = 0.0
            reward += bw_bonus

            return reward

        # ── Normal step: weighted multi-objective ─────────────────
        w_d, w_l, w_p = self._get_weights(episode_progress)

        r_delay    = self._r_delay(link_delay)
        r_loss     = self._r_loss(link_loss_rate)
        r_progress = self._r_progress(prev_dist_to_dst, curr_dist_to_dst)

        # Queue penalty (small weight)
        r_queue = self._r_queue(next_queue) * 0.1

        # FIX 3: Hop penalty tăng -0.08 → -0.12
        hop_penalty = self.HOP_PENALTY

        # BW-aware term: nhỏ để không lấn át delay objective
        r_bw = self._r_bandwidth(link_utilization) * self.bw_coef

        total_reward = (
            w_d * r_delay
            + w_l * r_loss
            + w_p * r_progress
            + r_queue
            + hop_penalty
            + r_bw   # MỚI: BW utilization awareness
        )
        return float(total_reward)

    def explain(self, link_delay, link_loss_rate=0.0, link_jitter=0.0,
                next_queue=0.0, arrived=False, loop=False, timeout=False,
                total_delay=0.0, total_loss_rate=0.0, n_hops=0,
                prev_dist_to_dst=0.0, curr_dist_to_dst=0.0,
                episode_progress=0.5) -> str:
        r = self.compute(
            link_delay, link_loss_rate, link_jitter, next_queue,
            arrived, loop, timeout, total_delay, total_loss_rate,
            n_hops, prev_dist_to_dst, curr_dist_to_dst, episode_progress
        )
        if loop:
            return f"reward={r:.2f}  [LOOP PENALTY]"
        if timeout:
            return f"reward={r:.2f}  [TIMEOUT PENALTY]"
        if arrived:
            return (f"reward={r:.2f}  [ARRIVED | "
                    f"delay={total_delay:.1f}ms loss={total_loss_rate:.3f} "
                    f"hops={n_hops}]")

        w_d, w_l, w_p = self._get_weights(episode_progress)
        r_d = self._r_delay(link_delay)
        r_l = self._r_loss(link_loss_rate)
        r_p = self._r_progress(prev_dist_to_dst, curr_dist_to_dst)
        return (
            f"reward={r:.4f} ["
            f"delay:{r_d:.3f}×{w_d:.2f} "
            f"loss:{r_l:.3f}×{w_l:.2f} "
            f"prog:{r_p:.3f}×{w_p:.2f} | "
            f"hop_pen={self.HOP_PENALTY:.2f} | "
            f"p={episode_progress:.0%}]"
        )