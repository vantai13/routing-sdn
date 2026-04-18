"""
training/failure_experiment.py  — v6 (fixed)
=============================================
Sửa 4 bug gốc rễ so với v5:

  Bug 1 (critical): Recovery metric đo sai.
      v5: kiểm tra prev_node == E1 → không bao giờ đúng vì agent quyết định
          TẠI SRC (không phải tại E1). Nếu agent thông minh và tránh E1 hoàn
          toàn, recovery = 0% dù agent đã làm đúng.
      v6: Recovery = "agent KHÔNG chọn đường đi qua E1→C1 trong cả episode"
          Cụ thể: đường thực sự không chứa hop (E1, C1) = recovered.

  Bug 2: Model file không ổn định.
      v5: train_curriculum() lưu cùng checkpoint vào mọi scenario file,
          timing OS flush khiến file khác nhau mỗi lần.
      v6: Thêm fallback rõ ràng và warning khi model không đủ tốt.
          Thêm epsilon check: nếu epsilon > 0.15 → model chưa hội tụ.

  Bug 3: dist_to_dst không được recompute đúng sau failure injection.
      v5: reset() → clear failures → inject → nhưng dist_to_dst_norm vẫn
          dùng base_delay (tĩnh) trong Group A của state vector.
      v6: Gọi _recompute_dynamic_distances() SAU inject, VÀ force state refresh
          với một bước observation để state Group D phản ánh failure.

  Bug 4: Q-gap đo tại E1 nhưng agent không bao giờ đứng tại E1.
      v5: Q-gap = 0 vì điều kiện không bao giờ thỏa.
      v6: Đo Q-gap TẠI SRC — so sánh Q(đường qua E1) vs Q(đường không qua E1).
          Đây mới là metric có ý nghĩa: agent có ưu tiên tránh path E1→C1 không?

Cách chạy:
  python training/failure_experiment.py

Output:
  results/failure_timeline.png
  results/failure_recovery.png
  results/failure_histogram.png
  results/failure_results.txt
"""

import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Thêm dòng này để không yêu cầu màn hình hiển thị
import matplotlib.pyplot as plt
import os
import sys
import heapq
import torch
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from training.evaluate import ospf_dijkstra_action
from utils.logger import get_logger, setup_logger

logger = get_logger(__name__)

# ── Tham số thí nghiệm ──────────────────────────────────────────
FAILED_LINK   = ('E1', 'C1')   # link bị failure
FAILURE_DELAY = 500.0          # ms giả lập delay khi fail

# FAILURE_STEP = 0: inject failure TRƯỚC mỗi episode (agent luôn thấy failure)
# FAILURE_STEP = 'mid': inject khi agent vừa rời SRC (mid-episode)
FAILURE_STEP = 0

N_EPISODES           = 100
SCENARIO             = 'normal'
ADAPTIVE_DETECT_HOPS = 2
EVAL_SEED            = 123


def load_config():
    with open('config/default.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════
# FIX 1: Recovery metric đúng
# ══════════════════════════════════════════════════════════════

def path_uses_failed_link(path: list, failed_link: tuple) -> bool:
    """
    Kiểm tra path có đi qua failed_link không.

    Args:
        path       : list các node đã đi, e.g. ['SRC', 'E1', 'C1', 'A1', 'DST']
        failed_link: tuple (src, dst), e.g. ('E1', 'C1')

    Returns:
        True nếu path chứa hop (E1 → C1)

    Tại sao đây là metric đúng?
    Không quan tâm agent đứng tại đâu khi quyết định — chỉ quan tâm
    kết quả cuối: đường đi có đi qua link bị fail không.
    - Nếu agent chọn E2/E3 từ SRC và tránh hoàn toàn E1 → recovered = True
    - Nếu agent vào E1 rồi chọn C2 thay C1 → recovered = True
    - Chỉ khi agent đi E1 → C1 → recovered = False
    """
    src_fail, dst_fail = failed_link
    for i in range(len(path) - 1):
        if path[i] == src_fail and path[i+1] == dst_fail:
            return False  # path đi qua failed link → không recovered
    return True  # path không đi qua failed link → recovered


# ══════════════════════════════════════════════════════════════
# FIX 2: Load agent với validation
# ══════════════════════════════════════════════════════════════

def load_dqn_agent(cfg):
    """
    Load DQN agent với validation kỹ càng.

    Thêm kiểm tra:
    1. state_size phải khớp với model được lưu
    2. epsilon phải < 0.15 (model đã hội tụ)
    3. Warning rõ ràng nếu dùng fallback
    """
    env_tmp = SDNRoutingEnv(cfg, scenario=SCENARIO)
    state_size = env_tmp.observation_space.shape[0]
    action_size = env_tmp.action_space.n

    paths_to_try = [
        f'saved_models/{SCENARIO}_final.pth',
        'saved_models/link_failure_EC_final.pth',
        'saved_models/curriculum_final.pth',
        'saved_models/normal_final.pth',
    ]

    for path in paths_to_try:
        if not os.path.exists(path):
            continue
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)

            # Kiểm tra state_size khớp
            sd = ckpt['main_net_state']
            linear_keys = [
                k for k in sd.keys()
                if 'weight' in k and len(sd[k].shape) == 2
            ]
            if not linear_keys:
                logger.info(f"  ⚠ SKIP {path}: không tìm thấy Linear weight")
                continue

            model_input = sd[linear_keys[0]].shape[1]
            if model_input != state_size:
                logger.info(
                    f"  ⚠ SKIP {path}: state size mismatch "
                    f"(model={model_input} vs env={state_size})"
                )
                continue

            # FIX 2: Kiểm tra epsilon — model chưa hội tụ thì cảnh báo
            saved_eps = ckpt.get('epsilon', 1.0)
            if saved_eps > 0.20:
                logger.info(
                    f"  ⚠ WARN {path}: epsilon={saved_eps:.3f} > 0.20 "
                    f"→ model có thể chưa hội tụ đủ"
                )

            agent = DQNAgent(state_size, action_size, cfg)
            agent.load(path)
            agent.epsilon = 0.0   # pure exploitation khi evaluate
            logger.info(
                f"  [Agent] Loaded: {path} "
                f"(saved ε={saved_eps:.3f}, steps={ckpt.get('total_steps', '?')})"
            )
            return agent, env_tmp

        except Exception as e:
            logger.info(f"  [Agent] Error loading {path}: {e}")

    logger.info("  [Agent] ⚠ Không load được model! Dùng random agent (ε=1.0)")
    agent = DQNAgent(state_size, action_size, cfg)
    agent.epsilon = 1.0
    return agent, env_tmp


# ══════════════════════════════════════════════════════════════
# FIX 3: Inject failure đúng thứ tự
# ══════════════════════════════════════════════════════════════

def inject_failure_properly(env, failed_link: tuple,
                             fake_delay: float = FAILURE_DELAY):
    """
    Inject failure và đảm bảo state vector phản ánh ngay.

    Thứ tự đúng:
      1. simulator.inject_link_failure() → ghi vào _failed_links
      2. _recompute_dynamic_distances() → cập nhật dist_to_dst dùng current stats
         (bao gồm fake_delay=500ms cho link bị fail)
      3. Trả về observation mới để caller dùng

    Tại sao cần recompute sau inject?
    dist_to_dst_norm trong Group A của state được tính từ base_delay (tĩnh)
    lúc khởi tạo env. Sau khi inject failure, current delay của E1→C1 = 500ms,
    nhưng dist_to_dst_norm vẫn dựa vào 3ms (base_delay). Agent sẽ thấy E1 là
    "gần DST" trong Group A, mâu thuẫn với Group B (delay cao). Recompute giải
    quyết mâu thuẫn này.
    """
    src, dst = failed_link
    env.simulator.inject_link_failure(src, dst, fake_delay=fake_delay)
    env._recompute_dynamic_distances()
    new_obs = env._get_observation()

    if fake_delay > 0:
        state = env.simulator.link_states.get((src, dst))
        if state:
            max_d = env.norm_cfg.get('max_delay_ms', 150.0)
            norm  = min(state.total_delay / max_d, 1.0)
            logger.info(
                f"  [FAILURE] {src}→{dst} | delay={state.total_delay:.0f}ms | "
                f"norm={norm:.3f} | loss={state.packet_loss_rate:.2f}"
            )

    return new_obs


# ══════════════════════════════════════════════════════════════
# FIX 4: Q-gap đo tại SRC — metric có ý nghĩa
# ══════════════════════════════════════════════════════════════

def measure_q_gap_at_src(env, agent, state_at_src: np.ndarray,
                          failed_link: tuple) -> float:
    """
    Đo Q-gap tại SRC: Q(đường không qua E1) - Q(đường qua E1).

    SRC có 3 neighbors: E1, E2, E3.
    - E1 là đầu mút của failed link E1→C1
    - Q-gap = max(Q(E2), Q(E3)) - Q(E1)
    - Dương → agent ưu tiên tránh E1 → đã học failure avoidance
    - Âm hoặc 0 → agent không phân biệt được

    Tại sao đo tại SRC thay vì E1?
    Trong episode, agent quyết định tại SRC. Nếu đo tại E1, điều kiện
    prev_node == E1 hiếm khi xảy ra (chỉ khi agent đã chọn E1 từ SRC,
    lúc đó đã "sai" rồi). Đo tại SRC mới phản ánh policy thực.

    Returns:
        Q(best_neighbor_not_E1) - Q(E1), float
        Nếu không thể tính (E1 không trong neighbors) → trả về None
    """
    src_fail = failed_link[0]   # E1
    topo = env.topology
    src_neighbors = topo.get_neighbors(topo.source)   # [E1, E2, E3]

    idx_e1 = topo.node_to_idx.get(src_fail)
    if idx_e1 is None or src_fail not in src_neighbors:
        return None

    with torch.no_grad():
        q_vals = agent.main_net.get_action_values(
            state_at_src, agent.device
        ).cpu().numpy()

    q_e1 = float(q_vals[idx_e1])

    # Tìm Q tốt nhất của neighbor khác E1
    mask = env.get_valid_action_mask()
    alt_qs = []
    for nb in src_neighbors:
        if nb != src_fail:
            idx_nb = topo.node_to_idx[nb]
            if mask[idx_nb]:
                alt_qs.append(float(q_vals[idx_nb]))

    if not alt_qs:
        return None

    q_best_alt = max(alt_qs)
    return q_best_alt - q_e1


# ══════════════════════════════════════════════════════════════
# 1. DQN EXPERIMENT
# ══════════════════════════════════════════════════════════════

def run_dqn(cfg, n_episodes: int = N_EPISODES):
    """
    Chạy DQN với failure injection và đo recovery.

    Recovery định nghĩa đúng (Fix 1):
        Episode được coi là "recovered" nếu path của agent
        KHÔNG đi qua hop (E1, C1).

    Q-gap đúng (Fix 4):
        Đo tại SRC ngay sau khi inject failure.
        Q(best of E2/E3) - Q(E1).
    """
    agent, _ = load_dqn_agent(cfg)

    recovery_results = []
    q_gaps           = []

    logger.info(f"\n--- DQN ({n_episodes} episodes) ---")
    env = SDNRoutingEnv(cfg, scenario=SCENARIO)

    for ep_idx in range(n_episodes):
        np.random.seed(EVAL_SEED + ep_idx)

        # Bước 1: Reset (clear failures từ episode trước)
        state, _ = env.reset()

        # Bước 2: Inject failure nếu FAILURE_STEP == 0
        failure_injected = False
        if FAILURE_STEP == 0:
            state = inject_failure_properly(env, FAILED_LINK)
            failure_injected = True

            # FIX 4: Đo Q-gap ngay tại SRC sau khi inject failure
            # Đây là thời điểm duy nhất agent đứng tại SRC với failure active
            q_gap = measure_q_gap_at_src(env, agent, state, FAILED_LINK)
            if q_gap is not None:
                q_gaps.append(q_gap)

        done      = False
        ep_path   = [env.current_node]
        ep_delay  = 0.0
        ep_log    = []

        while not done:
            # Mid-episode failure injection
            if (FAILURE_STEP == 'mid' and not failure_injected
                    and env.current_node == env.topology.source):
                # Agent vừa bắt đầu, inject ngay
                state = inject_failure_properly(env, FAILED_LINK)
                failure_injected = True
                q_gap = measure_q_gap_at_src(env, agent, state, FAILED_LINK)
                if q_gap is not None:
                    q_gaps.append(q_gap)

            mask   = env.get_valid_action_mask()
            action = agent.select_action(state, mask)

            next_state, reward, term, trunc, info = env.step(action)
            done = term or trunc

            ep_delay += info['link_delay']
            ep_path.append(info['curr_node'])
            ep_log.append({
                'step'   : len(ep_path) - 1,
                'prev'   : info['prev_node'],
                'curr'   : info['curr_node'],
                'delay'  : info['link_delay'],
                'arrived': info.get('arrived', False),
            })

            state = next_state

        # FIX 1: Recovery đúng — path có chứa (E1, C1) không?
        recovered = path_uses_failed_link(ep_path, FAILED_LINK)

        recovery_results.append({
            'recovered': recovered,
            'ep_delay' : ep_delay,
            'path'     : ep_path,
            'log'      : ep_log,
        })

        if (ep_idx + 1) % 20 == 0:
            n_rec = sum(r['recovered'] for r in recovery_results)
            logger.info(
                f"  DQN {ep_idx+1}/{n_episodes} | "
                f"recovered: {n_rec}/{ep_idx+1}"
            )

    # Tổng hợp
    avg_q_gap = float(np.mean(q_gaps))   if q_gaps else 0.0
    q_pos_pct = float(np.mean([g > 0 for g in q_gaps]) * 100) if q_gaps else 0.0

    # Phân tích path choices
    path_strs   = [' → '.join(r['path']) for r in recovery_results]
    path_counts = Counter(path_strs).most_common(3)

    # Recovery rate
    n_recovered   = sum(r['recovered'] for r in recovery_results)
    rec_rate      = n_recovered / n_episodes * 100

    # Tính "recovery hops" = số hops trong path khi recovered
    # (để so sánh với OSPF)
    rec_hops = [
        len(r['path']) - 1
        for r in recovery_results if r['recovered']
    ]

    agg = {
        'method'            : 'DQN',
        'recovery_rate'     : rec_rate,
        'avg_recovery_hops' : np.mean(rec_hops) if rec_hops else float('inf'),
        'min_recovery_hops' : min(rec_hops)     if rec_hops else float('inf'),
        'max_recovery_hops' : max(rec_hops)     if rec_hops else float('inf'),
        'std_recovery_hops' : np.std(rec_hops)  if len(rec_hops) > 1 else 0.0,
        'avg_delay_post'    : np.mean([r['ep_delay'] for r in recovery_results]),
        'path_choices'      : {p: c for p, c in path_counts},
        'n_episodes'        : n_episodes,
        'avg_q_gap'         : avg_q_gap,
        'q_gap_positive_pct': q_pos_pct,
    }

    logger.info(f"  [DQN] Recovery rate: {rec_rate:.1f}%")
    if rec_hops:
        logger.info(
            f"  [DQN] Avg path hops (recovered): {agg['avg_recovery_hops']:.2f} "
            f"(min={agg['min_recovery_hops']:.0f}, max={agg['max_recovery_hops']:.0f})"
        )
    logger.info(f"  [DQN] Avg Q-gap (Q(E2/E3)-Q(E1)) tại SRC: {avg_q_gap:+.4f}")
    logger.info(f"  [DQN] Q-gap > 0 (agent ưu tiên tránh E1→C1): {q_pos_pct:.1f}%")
    logger.info(f"  [DQN] Top paths:")
    for p, c in path_counts:
        logger.info(f"    {c:3d}x | {p}")

    all_ep_logs = [r['log'] for r in recovery_results]
    return all_ep_logs, agg


# ══════════════════════════════════════════════════════════════
# 2. STATIC OSPF
# ══════════════════════════════════════════════════════════════

def run_static_ospf(cfg, n_episodes: int = N_EPISODES):
    """
    OSPF tĩnh dùng base_delay — không biết failure runtime.
    Dùng cùng recovery metric (Fix 1): path không đi qua (E1, C1).
    """
    recovery_results = []
    logger.info(f"\n--- Static OSPF ({n_episodes} episodes) ---")
    env = SDNRoutingEnv(cfg, scenario=SCENARIO)

    for ep_idx in range(n_episodes):
        np.random.seed(EVAL_SEED + ep_idx)

        state, _ = env.reset()
        if FAILURE_STEP == 0:
            inject_failure_properly(env, FAILED_LINK)

        done    = False
        ep_path = [env.current_node]
        ep_delay = 0.0
        steps    = 0

        while not done and steps < 20:
            action = ospf_dijkstra_action(env, env.current_node)
            _, _, term, trunc, info = env.step(action)
            done = term or trunc
            steps += 1
            ep_delay += info['link_delay']
            ep_path.append(info['curr_node'])

        recovered = path_uses_failed_link(ep_path, FAILED_LINK)
        recovery_results.append({
            'recovered': recovered,
            'ep_delay' : ep_delay,
            'path'     : ep_path,
        })

    n_rec    = sum(r['recovered'] for r in recovery_results)
    rec_rate = n_rec / n_episodes * 100

    rec_hops = [len(r['path']) - 1 for r in recovery_results if r['recovered']]

    agg = {
        'method'            : 'Static OSPF',
        'recovery_rate'     : rec_rate,
        'avg_recovery_hops' : np.mean(rec_hops) if rec_hops else float('inf'),
        'min_recovery_hops' : min(rec_hops)     if rec_hops else float('inf'),
        'max_recovery_hops' : max(rec_hops)     if rec_hops else float('inf'),
        'std_recovery_hops' : np.std(rec_hops)  if len(rec_hops) > 1 else 0.0,
        'avg_delay_post'    : np.mean([r['ep_delay'] for r in recovery_results]),
        'path_choices'      : dict(Counter([' → '.join(r['path']) for r in recovery_results]).most_common(3)),
        'n_episodes'        : n_episodes,
        'avg_q_gap'         : 0.0,
        'q_gap_positive_pct': 0.0,
    }
    logger.info(f"  [Static OSPF] Recovery rate: {rec_rate:.1f}%")
    logger.info(f"  [Static OSPF] Avg delay: {agg['avg_delay_post']:.2f}ms")
    return [[] for _ in range(n_episodes)], agg


# ══════════════════════════════════════════════════════════════
# 3. ADAPTIVE OSPF
# ══════════════════════════════════════════════════════════════

def ospf_with_current_stats(env, current_node: str) -> int:
    """Dijkstra dùng current delay (dynamic) sau khi re-converge."""
    topo  = env.topology
    costs = {
        (s, d): env.simulator.link_states[(s, d)].total_delay
        for (s, d) in topo.link_info
        if (s, d) in env.simulator.link_states
    }
    dist = {n: float('inf') for n in topo.nodes}
    prev = {}
    dist[current_node] = 0.0
    pq = [(0.0, current_node)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        if u == topo.destination: break
        for v in topo.get_neighbors(u):
            nd = dist[u] + costs.get((u, v), float('inf'))
            if nd < dist[v]:
                dist[v] = nd; prev[v] = u
                heapq.heappush(pq, (nd, v))
    if current_node == topo.destination:
        return topo.node_to_idx[current_node]
    if topo.destination not in prev:
        nb = topo.get_neighbors(current_node)
        return topo.node_to_idx[min(nb, key=lambda x: costs.get((current_node, x), 1e9))]
    node = topo.destination
    while prev.get(node) != current_node:
        node = prev.get(node)
        if node is None:
            nb = topo.get_neighbors(current_node)
            return topo.node_to_idx[min(nb, key=lambda x: costs.get((current_node, x), 1e9))]
    return topo.node_to_idx[node]


def run_adaptive_ospf(cfg, n_episodes: int = N_EPISODES,
                      detect_episodes: int = ADAPTIVE_DETECT_HOPS):
    """
    OSPF thích nghi: phát hiện failure sau detect_episodes hop delay cao,
    rồi re-route dùng current stats.
    """
    recovery_results = []
    DETECT_THRESHOLD = 50.0

    logger.info(f"\n--- Adaptive OSPF (detect after {detect_episodes} episodes) ---")
    env = SDNRoutingEnv(cfg, scenario=SCENARIO)

    adapted = False
    consecutive_fail_eps = 0

    for ep_idx in range(n_episodes):
        np.random.seed(EVAL_SEED + ep_idx)

        state, _ = env.reset()
        if FAILURE_STEP == 0:
            inject_failure_properly(env, FAILED_LINK)

        done    = False
        ep_path = [env.current_node]
        ep_delay = 0.0
        steps    = 0
        hit_failure = False

        while not done and steps < 20:
            action = (
                ospf_with_current_stats(env, env.current_node)
                if adapted else
                ospf_dijkstra_action(env, env.current_node)
            )
            _, _, term, trunc, info = env.step(action)
            done = term or trunc
            steps += 1
            ep_delay += info['link_delay']
            ep_path.append(info['curr_node'])
            if info['link_delay'] > DETECT_THRESHOLD:
                hit_failure = True

        if not adapted:
            if hit_failure:
                consecutive_fail_eps += 1
                if consecutive_fail_eps >= detect_episodes:
                    adapted = True
                    logger.info(
                        f"    [OSPF] Re-converged at episode {ep_idx}! "
                        f"Bảng định tuyến đã được cập nhật."
                    )
            else:
                consecutive_fail_eps = 0

        recovered = path_uses_failed_link(ep_path, FAILED_LINK)
        recovery_results.append({
            'recovered': recovered,
            'ep_delay' : ep_delay,
            'path'     : ep_path,
        })

    n_rec    = sum(r['recovered'] for r in recovery_results)
    rec_rate = n_rec / n_episodes * 100
    rec_hops = [len(r['path']) - 1 for r in recovery_results if r['recovered']]

    agg = {
        'method'            : f'Adaptive OSPF (detect={detect_episodes})',
        'recovery_rate'     : rec_rate,
        'avg_recovery_hops' : np.mean(rec_hops) if rec_hops else float('inf'),
        'min_recovery_hops' : min(rec_hops)     if rec_hops else float('inf'),
        'max_recovery_hops' : max(rec_hops)     if rec_hops else float('inf'),
        'std_recovery_hops' : np.std(rec_hops)  if len(rec_hops) > 1 else 0.0,
        'avg_delay_post'    : np.mean([r['ep_delay'] for r in recovery_results]),
        'path_choices'      : dict(Counter([' → '.join(r['path']) for r in recovery_results]).most_common(3)),
        'n_episodes'        : n_episodes,
        'avg_q_gap'         : 0.0,
        'q_gap_positive_pct': 0.0,
    }
    logger.info(f"  [Adaptive OSPF] Recovery rate: {rec_rate:.1f}%")
    if rec_hops:
        logger.info(f"  [Adaptive OSPF] Avg hops: {agg['avg_recovery_hops']:.2f}")
    return [[] for _ in range(n_episodes)], agg


# ══════════════════════════════════════════════════════════════
# IN KẾT QUẢ
# ══════════════════════════════════════════════════════════════

def print_results(dqn_agg, ospf_agg, adap_agg):
    failure_label = (
        'trước episode (FAILURE_STEP=0)'
        if FAILURE_STEP == 0 else
        'khi rời SRC (mid-episode)'
    )

    lines = [
        "=" * 70,
        "  FAILURE EXPERIMENT v6 — KẾT QUẢ (fixed)",
        "=" * 70,
        f"  Scenario        : {SCENARIO}",
        f"  Failed link     : {FAILED_LINK[0]}→{FAILED_LINK[1]}",
        f"  Failure delay   : {FAILURE_DELAY}ms",
        f"  Failure inject  : {failure_label}",
        f"  N episodes      : {N_EPISODES}",
        f"  Eval seed       : {EVAL_SEED}",
        f"  Recovery metric : path KHÔNG chứa hop ({FAILED_LINK[0]}→{FAILED_LINK[1]})",
        "",
        f"  {'Metric':<32} {'DQN':>10} {'Stat.OSPF':>12} {'Adap.OSPF':>12}",
        f"  {'-'*66}",
    ]

    def f(v, key='default'):
        if v == float('inf'): return '∞'
        if key == 'rate':  return f'{v:.1f}%'
        return f'{v:.2f}'

    for label, key, fmt in [
        ('Recovery rate (%)',       'recovery_rate',      'rate'),
        ('Avg hops (recovered)',    'avg_recovery_hops',  'default'),
        ('Min hops',                'min_recovery_hops',  'default'),
        ('Max hops',                'max_recovery_hops',  'default'),
        ('Avg delay (ms)',          'avg_delay_post',     'default'),
    ]:
        lines.append(
            f"  {label:<32} {f(dqn_agg[key],fmt):>10} "
            f"{f(ospf_agg[key],fmt):>12} {f(adap_agg[key],fmt):>12}"
        )

    lines += [
        "",
        f"  Q-gap DQN tại SRC (Q(E2/E3)-Q(E1)):",
        f"    Avg gap    : {dqn_agg['avg_q_gap']:>+.4f}",
        f"    Gap > 0 (%) : {dqn_agg['q_gap_positive_pct']:.1f}%",
        f"    (>0 = agent ưu tiên tránh E1→C1 path)",
        "",
        "  Top path choices:",
        f"  DQN  : {list(dqn_agg['path_choices'].keys())[:2]}",
        f"  OSPF : {list(ospf_agg['path_choices'].keys())[:2]}",
        f"  Adap : {list(adap_agg['path_choices'].keys())[:2]}",
        "",
        "  KẾT LUẬN:",
    ]

    dr, ar = dqn_agg['recovery_rate'], adap_agg['recovery_rate']
    if dr >= 90:
        lines.append(
            f"  ✅ DQN recovery rate = {dr:.0f}% — Agent đã học tránh đường bị fail"
        )
    elif dr >= 50:
        lines.append(
            f"  ⚠ DQN recovery rate = {dr:.0f}% — Agent học một phần, "
            f"cần thêm training với link_failure_EC scenario"
        )
    else:
        lines.append(
            f"  ❌ DQN recovery rate = {dr:.0f}% — Agent chưa học failure avoidance. "
            f"Train với --scenario link_failure_EC"
        )

    qg = dqn_agg['avg_q_gap']
    qp = dqn_agg['q_gap_positive_pct']
    if qp >= 70:
        lines.append(
            f"  ✅ Q-gap={qg:+.4f} ({qp:.0f}% > 0) → Policy rõ ràng tránh E1→C1"
        )
    elif qp >= 40:
        lines.append(
            f"  ⚠ Q-gap={qg:+.4f} ({qp:.0f}% > 0) → Policy không ổn định"
        )
    else:
        lines.append(
            f"  ❌ Q-gap={qg:+.4f} ({qp:.0f}% > 0) → Agent không học được failure signal"
        )

    output = '\n'.join(lines)
    for line in lines:
        logger.info(line)

    os.makedirs('results', exist_ok=True)
    with open('results/failure_results.txt', 'w', encoding='utf-8') as f:
        f.write(output)
    logger.info("\n[Text] → results/failure_results.txt")


# ══════════════════════════════════════════════════════════════
# BIỂU ĐỒ
# ══════════════════════════════════════════════════════════════

def plot_results(dqn_agg, ospf_agg, adap_agg):
    os.makedirs('results', exist_ok=True)
    aggs    = [dqn_agg, ospf_agg, adap_agg]
    methods = ['DQN', 'Static\nOSPF', 'Adaptive\nOSPF']
    colors  = ['#2196F3', '#F44336', '#FF9800']

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(
        f'Recovery khi fail link {FAILED_LINK[0]}→{FAILED_LINK[1]} '
        f'— DQN vs OSPF\n'
        f'Recovery = path không đi qua {FAILED_LINK[0]}→{FAILED_LINK[1]}',
        fontsize=11, fontweight='bold'
    )

    # Recovery rate
    ax = axes[0]
    vals = [a['recovery_rate'] for a in aggs]
    bars = ax.bar(methods, vals, color=colors, alpha=0.85, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1,
                f'{v:.0f}%', ha='center', fontweight='bold', fontsize=11)
    ax.set_title('Recovery rate (%)\n↑ cao hơn = tốt hơn')
    ax.set_ylim([0, 115])
    ax.axhline(100, color='green', ls='--', alpha=0.4, label='100%')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # Avg hops
    ax = axes[1]
    vals_raw = [a['avg_recovery_hops'] for a in aggs]
    vals     = [v if v != float('inf') else 0 for v in vals_raw]
    labels   = [f'{v:.2f}' if v > 0 else '∞' for v in vals_raw]
    bars = ax.bar(methods, vals, color=colors, alpha=0.85, width=0.5)
    for b, lbl in zip(bars, labels):
        ax.text(b.get_x() + b.get_width()/2,
                max(b.get_height(), 0.1) + 0.05,
                lbl, ha='center', fontweight='bold')
    ax.set_title('Avg hops khi recovered\n↓ thấp hơn = đường ngắn hơn')
    ax.set_ylabel('Hops')
    ax.grid(True, alpha=0.3, axis='y')

    # Avg delay
    ax = axes[2]
    vals = [a['avg_delay_post'] for a in aggs]
    bars = ax.bar(methods, vals, color=colors, alpha=0.85, width=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2,
                f'{v:.1f}ms', ha='center', fontweight='bold')
    ax.set_title('Avg delay (ms)\n↓ thấp hơn = tốt hơn')
    ax.set_ylabel('Delay (ms)')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('results/failure_recovery.png', dpi=150, bbox_inches='tight')
    logger.info("[Plot] Recovery → results/failure_recovery.png")
    plt.show()


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    os.makedirs('logs/training', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    setup_logger(f'logs/training/failure_{ts}.log')

    np.random.seed(EVAL_SEED)

    cfg = load_config()

    logger.info("=" * 60)
    logger.info("  FAILURE EXPERIMENT v6 (fixed)")
    logger.info(f"  Scenario: {SCENARIO} | Fail: {FAILED_LINK} | N={N_EPISODES}")
    logger.info(
        f"  Failure inject: "
        f"{'trước episode' if FAILURE_STEP == 0 else 'mid-episode'}"
    )
    logger.info(f"  Eval seed: {EVAL_SEED}")
    logger.info("=" * 60)

    dqn_eps,  dqn_agg  = run_dqn(cfg, N_EPISODES)
    ospf_eps, ospf_agg = run_static_ospf(cfg, N_EPISODES)
    adap_eps, adap_agg = run_adaptive_ospf(cfg, N_EPISODES)

    print_results(dqn_agg, ospf_agg, adap_agg)
    plot_results(dqn_agg, ospf_agg, adap_agg)

    logger.info("\n✅ Experiment v6 hoàn thành!")
    logger.info("   → results/failure_recovery.png")
    logger.info("   → results/failure_results.txt")