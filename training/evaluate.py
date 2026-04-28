"""
training/evaluate.py
====================
So sánh 3 phương pháp routing — phiên bản chuẩn hóa logging.

  DQN  — học từ experience
  OSPF — Dijkstra trên base_delay tĩnh (B1)
  ECMP — Equal-Cost Multi-Path với base_delay tĩnh (B2)

Logging output:
  logs/simulation/evaluate_{ts}.log
  logs/simulation/{scenario}_{ts}_episodes.csv
  logs/simulation/{scenario}_{ts}_summary.json

Visualization output:
  results/simulation/*.png  (qua utils/visualize.py)

Cách chạy:
  python training/evaluate.py
"""

import csv
import heapq
import json
import yaml
import numpy as np
import os
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from utils.logger import get_logger, setup_logger

logger = get_logger(__name__)

# Timestamp toàn cục cho cả run — để CSV/JSON cùng prefix với .log
_RUN_TS = datetime.now().strftime('%Y%m%d_%H%M%S')


# ══════════════════════════════════════════════════════════════
# Load config
# ══════════════════════════════════════════════════════════════

def load_config(path: str = 'config/default.yaml') -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════
# B1: OSPF — Dijkstra trên base_delay tĩnh
# ══════════════════════════════════════════════════════════════

def ospf_dijkstra_action(env, current_node: str) -> int:
    """
    B1: OSPF thực sự — Dijkstra trên base_delay từ config.

    Dùng base_delay (tĩnh) thay vì current_stats (động):
    OSPF thực tế không biết delay thực ngay lập tức — nó dùng
    link cost đã configured. Đây mới là baseline công bằng với DQN.
    """
    topo = env.topology

    costs = {
        (src, dst): info['base_delay']
        for (src, dst), info in topo.link_info.items()
    }

    dist = {node: float('inf') for node in topo.nodes}
    prev = {}
    dist[current_node] = 0.0
    pq = [(0.0, current_node)]

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == topo.destination:
            break
        for v in topo.get_neighbors(u):
            w  = costs.get((u, v), float('inf'))
            nd = dist[u] + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if current_node == topo.destination:
        return topo.node_to_idx[current_node]

    if topo.destination not in prev:
        neighbors = topo.get_neighbors(current_node)
        best = min(neighbors, key=lambda nb: costs.get((current_node, nb), float('inf')))
        return topo.node_to_idx[best]

    node = topo.destination
    while prev.get(node) != current_node:
        node = prev.get(node)
        if node is None:
            neighbors = topo.get_neighbors(current_node)
            best = min(neighbors, key=lambda nb: costs.get((current_node, nb), float('inf')))
            return topo.node_to_idx[best]

    return topo.node_to_idx[node]


# Alias cho backward compatibility
ospf_select_action = ospf_dijkstra_action


# ══════════════════════════════════════════════════════════════
# B2: ECMP — Equal-Cost Multi-Path với base_delay tĩnh
# ══════════════════════════════════════════════════════════════

def ecmp_select_action(env, current_node: str,
                       epsilon_ratio: float = 0.1) -> int:
    """B2: ECMP — load balancing qua các đường có cost gần bằng nhau."""
    topo  = env.topology
    costs = {
        (src, dst): info['base_delay']
        for (src, dst), info in topo.link_info.items()
    }

    def shortest_to_dst(start: str) -> float:
        if start == topo.destination:
            return 0.0
        d = {n: float('inf') for n in topo.nodes}
        d[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            cost, u = heapq.heappop(pq)
            if cost > d[u]:
                continue
            if u == topo.destination:
                return cost
            for v in topo.get_neighbors(u):
                nd = d[u] + costs.get((u, v), float('inf'))
                if nd < d[v]:
                    d[v] = nd
                    heapq.heappush(pq, (nd, v))
        return d[topo.destination]

    neighbors = topo.get_neighbors(current_node)
    if not neighbors:
        return 0

    total_costs = {
        nb: costs.get((current_node, nb), float('inf')) + shortest_to_dst(nb)
        for nb in neighbors
    }
    best      = min(total_costs.values())
    threshold = best * (1 + epsilon_ratio)
    candidates = [nb for nb, c in total_costs.items() if c <= threshold]
    if not candidates:
        candidates = neighbors

    return topo.node_to_idx[np.random.choice(candidates)]


# ══════════════════════════════════════════════════════════════
# Load DQN agent
# ══════════════════════════════════════════════════════════════

def load_agent(scenario: str, cfg: dict) -> DQNAgent:
    env_tmp    = SDNRoutingEnv(cfg)
    state_size = env_tmp.observation_space.shape[0]
    agent      = DQNAgent(state_size, env_tmp.action_space.n, cfg)

    paths_to_try = [
        f'saved_models/{scenario}_final.pth',
        'saved_models/curriculum_final.pth',
        'saved_models/universal_final.pth',
        'saved_models/random_final.pth',
    ]

    for path in paths_to_try:
        if not os.path.exists(path):
            continue
        try:
            import torch
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            sd   = ckpt['main_net_state']

            linear_keys = [
                k for k in sd.keys()
                if 'weight' in k and len(sd[k].shape) == 2
            ]
            if not linear_keys:
                logger.info(f"  ⚠ SKIP {path}: không tìm thấy Linear weight")
                continue

            model_input_size = sd[linear_keys[0]].shape[1]
            if model_input_size != state_size:
                logger.info(f"  ⚠ SKIP {path}: state size mismatch "
                            f"({model_input_size} vs {state_size})")
                continue

            agent.load(path)
            agent.epsilon = 0.0
            logger.info(f"  ✓ Loaded: {path}")
            return agent

        except Exception as e:
            logger.info(f"  ⚠ Error loading {path}: {e}")

    logger.info(f"  ✗ No model found for {scenario}! Using random agent.")
    agent.epsilon = 1.0
    return agent


# ══════════════════════════════════════════════════════════════
# Episode runners (Helper/Legacy - Main eval flow uses _run_frozen)
# ══════════════════════════════════════════════════════════════

def run_episode_dqn(env, agent) -> dict:
    state, _ = env.reset()
    path, delays = [env.current_node], []
    done = False
    while not done:
        mask   = env.get_valid_action_mask()
        action = agent.select_action(state, mask)
        state, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        delays.append(info['link_delay'])
        path.append(info['curr_node'])
    return {
        'path'        : path,
        'total_delay' : sum(delays),
        'n_hops'      : len(delays),
        'arrived'     : info.get('arrived', False),
        'delays'      : delays,
    }


def run_episode_ospf(env) -> dict:
    env.reset()
    path, delays, done, steps = [env.current_node], [], False, 0
    while not done and steps < 20:
        action = ospf_dijkstra_action(env, env.current_node)
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        delays.append(info['link_delay'])
        path.append(info['curr_node'])
        steps += 1
    return {
        'path'        : path,
        'total_delay' : sum(delays),
        'n_hops'      : len(delays),
        'arrived'     : info.get('arrived', False),
        'delays'      : delays,
    }


def run_episode_ecmp(env) -> dict:
    env.reset()
    path, delays, done, steps = [env.current_node], [], False, 0
    while not done and steps < 20:
        action = ecmp_select_action(env, env.current_node)
        _, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        delays.append(info['link_delay'])
        path.append(info['curr_node'])
        steps += 1
    return {
        'path'        : path,
        'total_delay' : sum(delays),
        'n_hops'      : len(delays),
        'arrived'     : info.get('arrived', False),
        'delays'      : delays,
    }


# ══════════════════════════════════════════════════════════════
# Lưu logs — CSV + JSON (format nhất quán với mininet_logger)
# ══════════════════════════════════════════════════════════════

def _save_simulation_logs(summary: dict, ts: str = None):
    if ts is None:
        ts = _RUN_TS

    sc = summary['scenario']
    os.makedirs('logs/simulation', exist_ok=True)

    # ── Ghi CSV episodes ──────────────────────────────────────
    csv_path = f'logs/simulation/{sc}_{ts}_episodes.csv'
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'episode', 'method', 'path', 'n_hops',
            'total_delay_ms', 'throughput_mbps', 'packet_loss_pct', 
            'valid', 'scenario', 'platform', 'timestamp'
        ])
        writer.writeheader()

        n_eps = len(summary['dqn']['all_delays'])
        for i in range(n_eps):
            ts_ep = datetime.now().isoformat()
            
            for method, key in [('DQN', 'dqn'), ('OSPF', 'ospf'), ('ECMP', 'ecmp')]:
                delay = summary[key]['all_delays'][i]
                tput  = summary[key]['all_throughputs'][i]
                loss  = summary[key]['all_losses'][i]
                path  = summary[key]['all_paths'][i]
                
                n_hops = len(path.split(' → ')) - 1 if path else 0
                writer.writerow({
                    'episode'        : i + 1,
                    'method'         : method,
                    'path'           : path,
                    'n_hops'         : n_hops,
                    'total_delay_ms' : round(float(delay), 3),
                    'throughput_mbps': round(float(tput), 3),
                    'packet_loss_pct': round(float(loss)*100, 2),
                    'valid'          : 1 if delay > 0 else 0,
                    'scenario'       : sc,
                    'platform'       : 'simulation',
                    'timestamp'      : ts_ep,
                })

    # ── Ghi JSON summary ──────────────────────────────────────
    json_path = f'logs/simulation/{sc}_{ts}_summary.json'

    def _make_stats(delays, throughputs, losses, most_common_path):
        valid = [d for d in delays if d > 0]
        n = len(valid)
        std  = float(np.std(valid, ddof=1)) if n > 1 else 0.0
        ci95 = 1.96 * std / np.sqrt(n) if n > 0 else 0.0
        return {
            'n_valid'  : n,
            'n_total'  : len(delays),
            'mean'     : round(float(np.mean(valid)), 3)   if valid else None,
            'std'      : round(std, 3),
            'min'      : round(float(min(valid)), 3)        if valid else None,
            'max'      : round(float(max(valid)), 3)        if valid else None,
            'median'   : round(float(np.median(valid)), 3) if valid else None,
            'ci95'     : round(ci95, 3),
            'mean_tput': round(float(np.mean(throughputs)), 3) if throughputs else None,
            'mean_loss': round(float(np.mean(losses)), 4) if losses else None,
            'top_path' : most_common_path,
            'all'      : [round(d, 3) for d in delays],
            'all_tputs': [round(t, 3) for t in throughputs],
            'all_losses':[round(l, 4) for l in losses],
        }

    dqn_s  = _make_stats(summary['dqn']['all_delays'], summary['dqn']['all_throughputs'], summary['dqn']['all_losses'], summary['dqn']['most_common_path'])
    ospf_s = _make_stats(summary['ospf']['all_delays'], summary['ospf']['all_throughputs'], summary['ospf']['all_losses'], summary['ospf']['most_common_path'])
    ecmp_s = _make_stats(summary['ecmp']['all_delays'], summary['ecmp']['all_throughputs'], summary['ecmp']['all_losses'], summary['ecmp']['most_common_path'])

    imp_ospf = None
    if dqn_s['mean'] and ospf_s['mean'] and ospf_s['mean'] > 0:
        imp_ospf = round((ospf_s['mean'] - dqn_s['mean']) / ospf_s['mean'] * 100, 2)

    imp_ecmp = None
    if dqn_s['mean'] and ecmp_s['mean'] and ecmp_s['mean'] > 0:
        imp_ecmp = round((ecmp_s['mean'] - dqn_s['mean']) / ecmp_s['mean'] * 100, 2)

    json_data = {
        'scenario'              : sc,
        'platform'              : 'simulation',
        'timestamp'             : ts,
        'n_episodes'            : len(summary['dqn']['all_delays']),
        'start_time'            : datetime.now().isoformat(),
        'dqn'                   : dqn_s,
        'ospf'                  : ospf_s,
        'ecmp'                  : ecmp_s,
        'improvement_pct_ospf'  : imp_ospf,
        'improvement_pct_ecmp'  : imp_ecmp,
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    logger.info(f"  [Log] Episodes → {csv_path}")
    logger.info(f"  [Log] Summary  → {json_path}")


# ══════════════════════════════════════════════════════════════
# Snapshot / Restore — core của fair evaluation
# ══════════════════════════════════════════════════════════════

def _snap(env) -> dict:
    """
    Chụp lại toàn bộ network state sau inject_traffic().
    Dùng để replay cùng state cho DQN, OSPF, ECMP.
    """
    sim = env.simulator
    state = {}
    for link, ls in sim.link_states.items():
        state[link] = {
            'traffic_rate'     : ls.traffic_rate,
            'total_delay'      : ls.total_delay,
            'utilization'      : ls.utilization,
            'packet_loss_rate' : ls.packet_loss_rate,
            'queuing_delay'    : ls.queuing_delay,
        }
    state['__queues'] = dict(sim.queue_lengths)
    state['__dist_raw']  = dict(env.dist_to_dst_raw)
    state['__dist_norm'] = dict(env.dist_to_dst_norm)
    return state


def _restore(env, snap: dict):
    """
    Khôi phục env về snapshot state.
    Reset episode vars để cả 3 methods bắt đầu từ SRC.
    """
    sim = env.simulator
    for link, vals in snap.items():
        if isinstance(link, str) and link.startswith('__'):
            continue
        ls = sim.link_states[link]
        ls.traffic_rate     = vals['traffic_rate']
        ls.total_delay      = vals['total_delay']
        ls.utilization      = vals['utilization']
        ls.packet_loss_rate = vals['packet_loss_rate']
        ls.queuing_delay    = vals['queuing_delay']
    sim.queue_lengths.update(snap['__queues'])
    env.dist_to_dst_raw  = dict(snap['__dist_raw'])
    env.dist_to_dst_norm = dict(snap['__dist_norm'])

    # Reset episode state
    env.current_node   = env.topology.source
    env.visited_nodes  = {env.current_node}
    env.step_count     = 0
    env.path_taken     = [env.current_node]
    env.total_delay    = 0.0
    env.total_loss     = 0.0
    env._episode_progress = 0.5


# ══════════════════════════════════════════════════════════════
# Episode runner — FROZEN network (không gọi step_time)
# ══════════════════════════════════════════════════════════════

def _run_frozen(env, action_fn) -> dict:
    """
    Chạy routing episode trên FROZEN network state,
    đo lường thêm Throughput và Packet Loss.
    """
    # Freeze step_time — no-op trong suốt episode
    original_step_time = env.simulator.step_time
    env.simulator.step_time = lambda: None

    path       = [env.current_node]
    total_delay = 0.0
    info        = {'arrived': False, 'loop': False}

    prob_success = 1.0
    bottleneck_avail_bw = float('inf')

    try:
        state = env._get_observation()
        for _ in range(env.max_steps):
            u = env.current_node
            mask   = env.get_valid_action_mask()
            action = action_fn(env, state, mask)
            state, _, terminated, truncated, info = env.step(action)
            v = info['curr_node']

            total_delay += info.get('link_delay', 0.0)
            path.append(v)
            
            # Trích xuất dữ liệu đo Bandwidth và Packet Loss
            ls = env.simulator.link_states.get((u, v))
            # Mặc định capacity 100Mbps nếu không khai báo
            cap = env.topology.link_info.get((u, v), {}).get('base_bw', 100.0) 
            
            if ls:
                loss_rate = max(0.0, min(1.0, ls.packet_loss_rate))
                prob_success *= (1.0 - loss_rate)
                
                avail_bw = cap * max(0.0, 1.0 - ls.utilization)
                bottleneck_avail_bw = min(bottleneck_avail_bw, avail_bw)

            if terminated or truncated:
                break
    finally:
        # QUAN TRỌNG: luôn restore step_time dù có exception
        env.simulator.step_time = original_step_time

    if bottleneck_avail_bw == float('inf'):
        bottleneck_avail_bw = 0.0

    return {
        'path'        : path,
        'path_str'    : ' → '.join(path),
        'total_delay' : total_delay,
        'throughput'  : bottleneck_avail_bw,
        'packet_loss' : 1.0 - prob_success,
        'n_hops'      : len(path) - 1,
        'arrived'     : info.get('arrived', False),
    }


# ══════════════════════════════════════════════════════════════
# Action functions — closure pattern
# ══════════════════════════════════════════════════════════════

def _dqn_action(agent):
    """DQN greedy policy (epsilon=0)."""
    def _fn(env, state, mask):
        return agent.select_action(state, mask)
    return _fn


def _ospf_action():
    """OSPF: Dijkstra trên base_delay tĩnh."""
    def _fn(env, state, mask):
        return ospf_dijkstra_action(env, env.current_node)
    return _fn


def _ecmp_action():
    """ECMP: equal-cost multi-path."""
    def _fn(env, state, mask):
        return ecmp_select_action(env, env.current_node)
    return _fn


# training/evaluate.py — Replace main và compare_methods

# ══════════════════════════════════════════════════════════════
# REPLACE: compare_methods — thêm eval_mode parameter
# ══════════════════════════════════════════════════════════════

def compare_methods(scenario: str, n_episodes: int = 200,
                    config_path: str = 'config/default.yaml',
                    eval_mode: str = 'deterministic') -> dict:
    """
    So sánh DQN vs OSPF vs ECMP.
    
    Args:
        eval_mode: 
          'deterministic' - dùng *_eval scenarios (E1 luôn congested)
                            → measures performance under fixed conditions
          'stochastic'    - dùng training scenarios (random congested edge)
                            → measures generalization across distribution
    
    KHÁC BIỆT METHODOLOGY:
    - deterministic: agent có biết exactly congested edge nào (E1)
                     → "does agent learn optimal action given known state?"
    - stochastic: agent phải GENERALIZE
                  → "does agent transfer policy to unseen instantiations?"
    """
    from network.scenario_config import EVAL_SCENARIO_MAP

    cfg = load_config(config_path)

    logger.info(f"\nEvaluating scenario: '{scenario}' ({n_episodes} eps, mode={eval_mode})...")

    agent = load_agent(scenario, cfg)
    agent.epsilon = 0.0

    # KEY CHANGE: chọn eval scenario dựa trên mode
    if eval_mode == 'deterministic':
        eval_scenario = EVAL_SCENARIO_MAP.get(scenario, scenario)
        logger.info(f"  [Mode: DETERMINISTIC] Using '{eval_scenario}' (fixed congestion)")
    elif eval_mode == 'stochastic':
        eval_scenario = scenario  # dùng training scenario (có random)
        logger.info(f"  [Mode: STOCHASTIC] Using '{eval_scenario}' (randomized congestion)")
    else:
        raise ValueError(f"eval_mode phải là 'deterministic' hoặc 'stochastic', got '{eval_mode}'")

    env = SDNRoutingEnv(cfg, scenario=eval_scenario)

    dqn_results, ospf_results, ecmp_results = [], [], []
    dqn_fn  = _dqn_action(agent)
    ospf_fn = _ospf_action()
    ecmp_fn = _ecmp_action()

    for i in range(n_episodes):
        np.random.seed(i)
        env.reset()
        snap = _snap(env)

        _restore(env, snap)
        dqn_res = _run_frozen(env, dqn_fn)

        _restore(env, snap)
        ospf_res = _run_frozen(env, ospf_fn)

        _restore(env, snap)
        ecmp_res = _run_frozen(env, ecmp_fn)

        dqn_results.append(dqn_res)
        ospf_results.append(ospf_res)
        ecmp_results.append(ecmp_res)

    def _summarize(results):
        delays      = [r['total_delay'] for r in results]
        paths       = [r['path_str'] for r in results]
        throughputs = [r.get('throughput', 0.0) for r in results]
        losses      = [r.get('packet_loss', 0.0) for r in results]
        
        path_cnt = Counter(paths)
        valid    = [d for d in delays if d > 0]
        
        # MỚI: thêm CI95 cho confidence interval
        ci95 = 0.0
        if len(valid) > 1:
            std  = np.std(valid, ddof=1)
            ci95 = 1.96 * std / np.sqrt(len(valid))
        
        return {
            'avg_delay'       : float(np.mean(valid)) if valid else 0.0,
            'std_delay'       : float(np.std(valid)) if valid else 0.0,
            'ci95_delay'      : float(ci95),
            'min_delay'       : float(np.min(valid)) if valid else 0.0,
            'max_delay'       : float(np.max(valid)) if valid else 0.0,
            'avg_throughput'  : float(np.mean(throughputs)) if throughputs else 0.0,
            'avg_loss_pct'    : float(np.mean(losses)) * 100.0 if losses else 0.0,
            'success_rate'    : float(np.mean([r['arrived'] for r in results]) * 100),
            'all_delays'      : delays,
            'all_paths'       : paths,
            'all_throughputs' : throughputs,
            'all_losses'      : losses,
            'path_counts'     : path_cnt,
            'most_common_path': path_cnt.most_common(1)[0][0] if path_cnt else '',
            'path_diversity'  : len(path_cnt),  # MỚI: số unique paths
        }

    summary = {
        'scenario'  : scenario,
        'eval_mode' : eval_mode,
        'eval_scenario': eval_scenario,
        'dqn'       : _summarize(dqn_results),
        'ospf'      : _summarize(ospf_results),
        'ecmp'      : _summarize(ecmp_results),
    }

    _print_table(summary)
    _save_simulation_logs(summary, ts=_RUN_TS, eval_mode=eval_mode)
    return summary


# ══════════════════════════════════════════════════════════════
# REPLACE: _save_simulation_logs — thêm eval_mode vào tên file
# ══════════════════════════════════════════════════════════════

def _save_simulation_logs(summary: dict, ts: str = None, eval_mode: str = 'deterministic'):
    if ts is None:
        ts = _RUN_TS

    sc = summary['scenario']
    os.makedirs('logs/simulation', exist_ok=True)

    # KEY CHANGE: thêm eval_mode vào filename
    csv_path = f'logs/simulation/{sc}_{eval_mode}_{ts}_episodes.csv'
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'episode', 'method', 'path', 'n_hops',
            'total_delay_ms', 'throughput_mbps', 'packet_loss_pct', 
            'valid', 'scenario', 'eval_mode', 'platform', 'timestamp'
        ])
        writer.writeheader()

        n_eps = len(summary['dqn']['all_delays'])
        for i in range(n_eps):
            ts_ep = datetime.now().isoformat()
            
            for method, key in [('DQN', 'dqn'), ('OSPF', 'ospf'), ('ECMP', 'ecmp')]:
                delay = summary[key]['all_delays'][i]
                tput  = summary[key]['all_throughputs'][i]
                loss  = summary[key]['all_losses'][i]
                path  = summary[key]['all_paths'][i]
                
                n_hops = len(path.split(' → ')) - 1 if path else 0
                writer.writerow({
                    'episode'        : i + 1,
                    'method'         : method,
                    'path'           : path,
                    'n_hops'         : n_hops,
                    'total_delay_ms' : round(float(delay), 3),
                    'throughput_mbps': round(float(tput), 3),
                    'packet_loss_pct': round(float(loss)*100, 2),
                    'valid'          : 1 if delay > 0 else 0,
                    'scenario'       : sc,
                    'eval_mode'      : eval_mode,
                    'platform'       : 'simulation',
                    'timestamp'      : ts_ep,
                })

    json_path = f'logs/simulation/{sc}_{eval_mode}_{ts}_summary.json'

    def _make_stats(delays, throughputs, losses, most_common_path):
        valid = [d for d in delays if d > 0]
        n = len(valid)
        std  = float(np.std(valid, ddof=1)) if n > 1 else 0.0
        ci95 = 1.96 * std / np.sqrt(n) if n > 0 else 0.0
        return {
            'n_valid'  : n,
            'n_total'  : len(delays),
            'mean'     : round(float(np.mean(valid)), 3)   if valid else None,
            'std'      : round(std, 3),
            'min'      : round(float(min(valid)), 3)        if valid else None,
            'max'      : round(float(max(valid)), 3)        if valid else None,
            'median'   : round(float(np.median(valid)), 3) if valid else None,
            'ci95'     : round(ci95, 3),
            'mean_tput': round(float(np.mean(throughputs)), 3) if throughputs else None,
            'mean_loss': round(float(np.mean(losses)), 4) if losses else None,
            'top_path' : most_common_path,
            'all'      : [round(d, 3) for d in delays],
            'all_tputs': [round(t, 3) for t in throughputs],
            'all_losses':[round(l, 4) for l in losses],
        }

    dqn_s  = _make_stats(summary['dqn']['all_delays'], summary['dqn']['all_throughputs'], 
                         summary['dqn']['all_losses'], summary['dqn']['most_common_path'])
    ospf_s = _make_stats(summary['ospf']['all_delays'], summary['ospf']['all_throughputs'], 
                         summary['ospf']['all_losses'], summary['ospf']['most_common_path'])
    ecmp_s = _make_stats(summary['ecmp']['all_delays'], summary['ecmp']['all_throughputs'], 
                         summary['ecmp']['all_losses'], summary['ecmp']['most_common_path'])

    imp_ospf = None
    if dqn_s['mean'] and ospf_s['mean'] and ospf_s['mean'] > 0:
        imp_ospf = round((ospf_s['mean'] - dqn_s['mean']) / ospf_s['mean'] * 100, 2)

    imp_ecmp = None
    if dqn_s['mean'] and ecmp_s['mean'] and ecmp_s['mean'] > 0:
        imp_ecmp = round((ecmp_s['mean'] - dqn_s['mean']) / ecmp_s['mean'] * 100, 2)

    json_data = {
        'scenario'              : sc,
        'eval_mode'             : eval_mode,
        'eval_scenario'         : summary.get('eval_scenario', sc),
        'platform'              : 'simulation',
        'timestamp'             : ts,
        'n_episodes'            : len(summary['dqn']['all_delays']),
        'start_time'            : datetime.now().isoformat(),
        'dqn'                   : {**dqn_s, 'path_diversity': summary['dqn']['path_diversity']},
        'ospf'                  : {**ospf_s, 'path_diversity': summary['ospf']['path_diversity']},
        'ecmp'                  : {**ecmp_s, 'path_diversity': summary['ecmp']['path_diversity']},
        'improvement_pct_ospf'  : imp_ospf,
        'improvement_pct_ecmp'  : imp_ecmp,
    }

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    logger.info(f"  [Log] Episodes → {csv_path}")
    logger.info(f"  [Log] Summary  → {json_path}")


# ══════════════════════════════════════════════════════════════
# REPLACE: _print_table — show eval_mode trong header
# ══════════════════════════════════════════════════════════════

def _print_table(s: dict):
    sc        = s['scenario']
    eval_mode = s.get('eval_mode', 'deterministic')
    
    logger.info(f"\n{'='*68}")
    logger.info(f"  Kết quả — Scenario: {sc} | Mode: {eval_mode.upper()}")
    logger.info(f"{'='*68}")
    logger.info(f"  {'Metric':<25} {'DQN':>10} {'OSPF':>10} {'ECMP':>10}")
    logger.info(f"  {'-'*60}")

    for label, key, fmt_str in [
        ('Avg total delay (ms)', 'avg_delay', '{:>10.3f}'),
        ('Std delay (ms)',       'std_delay', '{:>10.3f}'),
        ('Min delay (ms)',       'min_delay', '{:>10.3f}'),
        ('Max delay (ms)',       'max_delay', '{:>10.3f}'),
        ('Avg throughput (Mbps)','avg_throughput', '{:>10.3f}'),
        ('Avg packet loss (%)',  'avg_loss_pct', '{:>10.3f}'),
        ('Success rate (%)',     'success_rate', '{:>10.1f}'),
        ('Path diversity',       'path_diversity', '{:>10d}'),  # MỚI
    ]:
        dv, ov, ev = s['dqn'][key], s['ospf'][key], s['ecmp'][key]
        
        if key in ('avg_throughput', 'success_rate', 'path_diversity'):
            better = (dv >= ov)
        else:
            better = (dv <= ov)
            
        marker = ' ✓' if better else ''
        dv_str = fmt_str.format(dv)
        ov_str = fmt_str.format(ov)
        ev_str = fmt_str.format(ev)
        
        logger.info(f"  {label:<25} {dv_str} {ov_str} {ev_str}{marker}")

    logger.info(f"\n  Path hay chọn nhất:")
    logger.info(f"  DQN  : {s['dqn']['most_common_path']}")
    logger.info(f"  OSPF : {s['ospf']['most_common_path']}")
    logger.info(f"  ECMP : {s['ecmp']['most_common_path']}")

    o, d, e = s['ospf']['avg_delay'], s['dqn']['avg_delay'], s['ecmp']['avg_delay']
    if o > 0:
        logger.info(f"\n  [Delay] DQN vs OSPF: {(o-d)/o*100:+.1f}%  "
                    f"({'tốt hơn' if d < o else 'kém hơn'})")
    if e > 0:
        logger.info(f"  [Delay] DQN vs ECMP: {(e-d)/e*100:+.1f}%  "
                    f"({'tốt hơn' if d < e else 'kém hơn'})")
                    
    o_tp, d_tp = s['ospf']['avg_throughput'], s['dqn']['avg_throughput']
    if o_tp > 0:
        logger.info(f"  [T-Put] DQN vs OSPF: {(d_tp-o_tp)/o_tp*100:+.1f}%  "
                    f"({'tốt hơn' if d_tp > o_tp else 'kém hơn'})")
    logger.info(f"{'='*68}")


def _print_comparison_table(all_results: dict):
    """
    MỚI: Print side-by-side comparison của 2 eval modes.
    Đây là TABLE QUAN TRỌNG NHẤT cho paper.
    """
    logger.info(f"\n{'='*78}")
    logger.info("  SIDE-BY-SIDE COMPARISON — DETERMINISTIC vs STOCHASTIC EVAL")
    logger.info(f"{'='*78}")
    logger.info(f"  {'Scenario':<20} {'Mode':<14} {'DQN':>10} {'OSPF':>10} {'Improv.':>10}")
    logger.info(f"  {'-'*68}")
    
    det_results = {s['scenario']: s for s in all_results.get('deterministic', [])}
    sto_results = {s['scenario']: s for s in all_results.get('stochastic', [])}
    
    for sc in det_results.keys():
        det = det_results[sc]
        sto = sto_results.get(sc)
        
        det_dqn  = det['dqn']['avg_delay']
        det_ospf = det['ospf']['avg_delay']
        det_imp  = (det_ospf - det_dqn) / det_ospf * 100 if det_ospf > 0 else 0
        
        logger.info(f"  {sc:<20} {'deterministic':<14} {det_dqn:>9.2f} {det_ospf:>9.2f} {det_imp:>+9.1f}%")
        
        if sto:
            sto_dqn  = sto['dqn']['avg_delay']
            sto_ospf = sto['ospf']['avg_delay']
            sto_imp  = (sto_ospf - sto_dqn) / sto_ospf * 100 if sto_ospf > 0 else 0
            
            logger.info(f"  {'':<20} {'stochastic':<14} {sto_dqn:>9.2f} {sto_ospf:>9.2f} {sto_imp:>+9.1f}%")
            
            # Generalization gap
            gap = det_imp - sto_imp
            marker = "✓ generalizes well" if abs(gap) < 10 else "⚠ generalization gap"
            logger.info(f"  {'':<20} {'gap':<14} {'':<9} {'':<9} {gap:>+9.1f}% {marker}")
        
        logger.info(f"  {'-'*68}")
    
    logger.info(f"{'='*78}")
# ══════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════

# training/evaluate.py — REPLACE __main__ block

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluation — DQN vs OSPF vs ECMP')
    parser.add_argument('--mode', type=str, default='both',
                        choices=['deterministic', 'stochastic', 'both'],
                        help='Evaluation mode: deterministic (fixed E1), stochastic (random), or both')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--config', type=str, default='config/default.yaml')
    args = parser.parse_args()
    
    os.makedirs('logs/simulation', exist_ok=True)
    os.makedirs('results/simulation', exist_ok=True)

    log_path = f'logs/simulation/evaluate_{_RUN_TS}.log'
    setup_logger(log_path)

    scenarios = [
        'bottleneck_E',
        'congestion_top',
        'link_failure_EC',
        'high_load',
    ]

    # Determine which modes to run
    if args.mode == 'both':
        modes = ['deterministic', 'stochastic']
    else:
        modes = [args.mode]
    
    logger.info("\n" + "="*68)
    logger.info("  EVALUATION — DQN vs OSPF (B1) vs ECMP (B2)")
    logger.info(f"  Modes : {modes}")
    logger.info(f"  Episodes per scenario: {args.episodes}")
    logger.info(f"  Log   : {log_path}")
    logger.info("="*68)
    
    all_results = {}  # {mode: [summaries]}
    
    for mode in modes:
        logger.info(f"\n{'#'*68}")
        logger.info(f"#  EVALUATION MODE: {mode.upper()}")
        logger.info(f"#  {'Fixed E1 congestion' if mode == 'deterministic' else 'Random congested edge per episode'}")
        logger.info(f"{'#'*68}")
        
        mode_summaries = []
        for sc in scenarios:
            summary = compare_methods(sc, n_episodes=args.episodes, 
                                      config_path=args.config,
                                      eval_mode=mode)
            if summary:
                mode_summaries.append(summary)
        
        all_results[mode] = mode_summaries

    # Print comparison table if both modes
    if len(modes) == 2:
        _print_comparison_table(all_results)
    
    # Visualizations
    for mode, summaries in all_results.items():
        if not summaries:
            continue
        try:
            from utils.visualize import run_all_visualizations
            save_dir = f'results/simulation/{mode}'
            os.makedirs(save_dir, exist_ok=True)
            run_all_visualizations(summaries, save_dir=save_dir)
            logger.info(f"\n[Visualize {mode}] → {save_dir}")
        except Exception as e:
            logger.info(f"[Visualize {mode}] Lỗi: {e}")

    logger.info("\n✅ Evaluation hoàn thành!")
    logger.info(f"   Logs    → logs/simulation/")
    logger.info(f"   Đồ thị → results/simulation/")


