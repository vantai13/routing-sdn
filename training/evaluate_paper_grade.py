"""
training/evaluate_paper_grade.py
═══════════════════════════════════════════════════════════════
Simulation Evaluation — Chuẩn Paper

4 Metrics chính (không có jitter vì Mininet không đo được):
  1. End-to-end Delay (ms) — tổng delay trên path
  2. Throughput (Mbps) — available bandwidth tại bottleneck
  3. Packet Loss Rate (%) — compound loss trên path
  4. Flow Completion Time (s) — thời gian truyền 10MB file

4 Scenarios:
  S1: Normal        — baseline 20-40% utilization
  S2: Bottleneck    — 1 nhánh Edge 80-93% utilization
  S3: Congestion    — 2 nhánh Edge congested
  S4: Link Failure  — 1 link Edge→Core degraded

3 Methods: DQN vs OSPF vs ECMP

Cách chạy:
    python training/evaluate_paper_grade.py

═══════════════════════════════════════════════════════════════
CÔNG THỨC TÍNH METRICS:
═══════════════════════════════════════════════════════════════

1. END-TO-END DELAY:
   delay = sum(link_delay_i)    (ms)
   link_delay = base_delay + queuing_delay
   queuing_delay = base_delay * rho/(1-rho)  [M/M/1 model]
   rho = utilization = traffic_rate / bandwidth

2. THROUGHPUT (Available Bandwidth):
   Tren moi link: available_bw = bandwidth * (1 - utilization)
   Path throughput = min(available_bw) tren tat ca links trong path
   Day la bottleneck bandwidth.

   Tai sao DQN throughput CAO HON OSPF?
   DQN chon duong it congested -> utilization thap -> available_bw cao
   OSPF chon shortest path -> co the di qua link congested 85%
   -> available_bw = 6Mbps * (1-0.85) = 0.9Mbps
   DQN tranh link do, di qua link 30% util
   -> available_bw = 6Mbps * (1-0.30) = 4.2Mbps

3. PACKET LOSS RATE:
   Compound loss: P(no_loss) = product(1 - loss_i) cho moi link
   Total loss = 1 - P(no_loss)
   loss_i > 0 khi utilization > 85% (threshold tu simulator)

4. FLOW COMPLETION TIME (FCT):
   FCT = file_size / throughput
   Voi file_size = 10MB = 80Mbit:
   FCT = 80 / throughput_mbps  (seconds)
   
   FCT != delay vi:
   Delay = thoi gian 1 packet di het path
   FCT = thoi gian truyen TOAN BO file
   Path delay thap nhung throughput thap (vi congested) -> FCT cao
   Path delay cao hon nhung throughput cao (vi khong congested) -> FCT thap
═══════════════════════════════════════════════════════════════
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

FCT_FILE_SIZE_MBITS = 80.0  # 10MB = 80Mbit
_RUN_TS = datetime.now().strftime('%Y%m%d_%H%M%S')

EVAL_SCENARIOS = [
    ('normal',          'S1: Normal Traffic'),
    ('bottleneck_E',    'S2: Single Bottleneck'),
    ('congestion_top',  'S3: Multi-path Congestion'),
    ('link_failure_EC', 'S4: Link Degradation'),
]


# ═══════════════════════════════════════════════════════════════
# BASELINES
# ═══════════════════════════════════════════════════════════════

def ospf_action(env, current_node):
    topo = env.topology
    costs = {(s, d): info['base_delay'] for (s, d), info in topo.link_info.items()}
    dist, prev = {n: float('inf') for n in topo.nodes}, {}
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
        nbs = topo.get_neighbors(current_node)
        return topo.node_to_idx[min(nbs, key=lambda n: costs.get((current_node, n), float('inf')))]
    node = topo.destination
    while prev.get(node) != current_node:
        node = prev.get(node)
        if node is None:
            nbs = topo.get_neighbors(current_node)
            return topo.node_to_idx[min(nbs, key=lambda n: costs.get((current_node, n), float('inf')))]
    return topo.node_to_idx[node]


def ecmp_action(env, current_node):
    topo = env.topology
    costs = {(s, d): info['base_delay'] for (s, d), info in topo.link_info.items()}
    def shortest(start):
        if start == topo.destination: return 0.0
        d = {n: float('inf') for n in topo.nodes}
        d[start] = 0.0
        pq = [(0.0, start)]
        while pq:
            c, u = heapq.heappop(pq)
            if c > d[u]: continue
            if u == topo.destination: return c
            for v in topo.get_neighbors(u):
                nd = d[u] + costs.get((u, v), float('inf'))
                if nd < d[v]:
                    d[v] = nd
                    heapq.heappush(pq, (nd, v))
        return d[topo.destination]
    neighbors = topo.get_neighbors(current_node)
    if not neighbors: return 0
    tc = {nb: costs.get((current_node, nb), float('inf')) + shortest(nb) for nb in neighbors}
    best = min(tc.values())
    cands = [nb for nb, c in tc.items() if c <= best * 1.1]
    return topo.node_to_idx[np.random.choice(cands)]


# ═══════════════════════════════════════════════════════════════
# LOAD
# ═══════════════════════════════════════════════════════════════

def load_config(path='config/default.yaml'):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_agent(scenario, cfg):
    import torch
    env_tmp = SDNRoutingEnv(cfg)
    ss = env_tmp.observation_space.shape[0]
    agent = DQNAgent(ss, env_tmp.action_space.n, cfg)
    for p in [f'saved_models/{scenario}_final.pth',
              'saved_models/curriculum_v2_final.pth',
              'saved_models/curriculum_final.pth',
              'saved_models/normal_final.pth']:
        if not os.path.exists(p): continue
        try:
            ckpt = torch.load(p, map_location='cpu', weights_only=False)
            sd = ckpt['main_net_state']
            keys = [k for k in sd if 'weight' in k and len(sd[k].shape) == 2]
            if keys and sd[keys[0]].shape[1] == ss:
                agent.load(p)
                agent.epsilon = 0.0
                print(f"  Loaded: {p}")
                return agent
        except: pass
    agent.epsilon = 1.0
    return agent


# ═══════════════════════════════════════════════════════════════
# EPISODE RUNNER
# ═══════════════════════════════════════════════════════════════

def run_episode(env, method, agent=None):
    state, _ = env.reset()
    path = [env.current_node]
    delays, losses, bws, utils = [], [], [], []
    done, steps = False, 0

    while not done and steps < 20:
        prev = env.current_node
        if method == 'DQN':
            mask = env.get_valid_action_mask()
            action = agent.select_action(state, mask)
        elif method == 'OSPF':
            action = ospf_action(env, env.current_node)
        else:
            action = ecmp_action(env, env.current_node)

        state, _, term, trunc, info = env.step(action)
        done = term or trunc
        steps += 1
        path.append(info['curr_node'])
        delays.append(info['link_delay'])
        losses.append(info.get('link_loss', 0.0))

        li = env.topology.link_info.get((prev, info['curr_node']), {})
        bws.append(li.get('base_bw', 0.0))
        utils.append(env.simulator.get_link_utilization(prev, info['curr_node']))

        if info.get('arrived') or info.get('loop') or info.get('timeout'):
            break

    total_delay = sum(delays)
    arrived = info.get('arrived', False)

    p_ok = 1.0
    for l in losses: p_ok *= (1.0 - l)
    total_loss = 1.0 - p_ok

    if bws and utils:
        avail = [bw * (1.0 - min(u, 0.99)) for bw, u in zip(bws, utils)]
        throughput = min(avail)
    else:
        throughput = 0.0

    fct = FCT_FILE_SIZE_MBITS / throughput if throughput > 0.01 else 999.0

    return {
        'path': path, 'total_delay': round(total_delay, 3),
        'n_hops': len(delays), 'arrived': arrived,
        'total_loss': round(total_loss, 6),
        'throughput': round(throughput, 3),
        'fct': round(fct, 3) if fct < 990 else 999.0,
    }


# ═══════════════════════════════════════════════════════════════
# STATS
# ═══════════════════════════════════════════════════════════════

def st(vals):
    v = [x for x in vals if x is not None and not np.isnan(x) and x < 990]
    if not v: return {'mean': None, 'std': None, 'median': None, 'min': None, 'max': None, 'ci95': None}
    n = len(v)
    s = float(np.std(v, ddof=1)) if n > 1 else 0.0
    return {'mean': round(float(np.mean(v)),3), 'std': round(s,3),
            'median': round(float(np.median(v)),3), 'min': round(float(min(v)),3),
            'max': round(float(max(v)),3), 'ci95': round(1.96*s/np.sqrt(n),3)}


# ═══════════════════════════════════════════════════════════════
# COMPARE
# ═══════════════════════════════════════════════════════════════

def compare(scenario, label, cfg, n_episodes=200):
    print(f"\nEvaluating scenario: '{scenario}' ({n_episodes} episodes)...")
    agent = load_agent(scenario, cfg)

    methods = ['DQN', 'OSPF', 'ECMP']
    R = {m: [] for m in methods}

    for ep in range(n_episodes):
        for m in methods:
            env = SDNRoutingEnv(cfg, scenario=scenario)
            env.set_episode_progress(1.0)
            np.random.seed(ep)
            R[m].append(run_episode(env, m, agent if m == 'DQN' else None))

    S = {}
    for m in methods:
        eps = R[m]
        S[m] = {
            'delay': st([e['total_delay'] for e in eps]),
            'throughput': st([e['throughput'] for e in eps]),
            'loss': st([e['total_loss'] for e in eps]),
            'fct': st([e['fct'] for e in eps]),
            'hops': st([e['n_hops'] for e in eps]),
            'success': round(np.mean([e['arrived'] for e in eps]) * 100, 1),
            'paths': Counter([' -> '.join(e['path']) for e in eps]).most_common(5),
        }

    # ── Print ──
    print(f"\n{'='*72}")
    print(f"  Results — {label}")
    print(f"{'='*72}")
    print(f"  {'Metric':<28} {'DQN':>12} {'OSPF':>12} {'ECMP':>12}")
    print(f"  {'-'*66}")

    for lbl, grp, key, pct in [
        ('Avg Delay (ms)',        'delay',      'mean', False),
        ('Std Delay (ms)',        'delay',      'std',  False),
        ('Min Delay (ms)',        'delay',      'min',  False),
        ('Max Delay (ms)',        'delay',      'max',  False),
        ('Avg Throughput (Mbps)', 'throughput',  'mean', False),
        ('Packet Loss (%)',       'loss',       'mean', True),
        ('Avg FCT (s) [10MB]',   'fct',        'mean', False),
        ('Success Rate (%)',      None,         None,   False),
    ]:
        vals = []
        for m in methods:
            if grp is None:
                vals.append(f"{S[m]['success']:.1f}")
            else:
                v = S[m][grp][key]
                if v is None: vals.append('N/A')
                elif pct: vals.append(f'{v*100:.3f}%')
                else: vals.append(f'{v:.3f}')
        print(f"  {lbl:<28} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    # Improvement
    dd, do_ = S['DQN']['delay']['mean'], S['OSPF']['delay']['mean']
    td, to_ = S['DQN']['throughput']['mean'], S['OSPF']['throughput']['mean']
    ld = S['DQN']['loss']['mean'] or 0
    lo = S['OSPF']['loss']['mean'] or 0
    fd, fo = S['DQN']['fct']['mean'], S['OSPF']['fct']['mean']

    print(f"\n  DQN vs OSPF:")
    if dd and do_:
        print(f"    Delay:      {(do_-dd)/do_*100:+.1f}% ({'tot hon' if dd<do_ else 'kem hon'})")
    if td and to_:
        print(f"    Throughput: {(td-to_)/to_*100:+.1f}% ({'cao hon' if td>to_ else 'thap hon'})")
    if lo > 0.0001:
        print(f"    Loss:       {(lo-ld)/lo*100:+.1f}% ({'it hon' if ld<lo else 'nhieu hon'})")
    if fd and fo:
        print(f"    FCT:        {(fo-fd)/fo*100:+.1f}% ({'nhanh hon' if fd<fo else 'cham hon'})")

    print(f"\n  DQN top paths:")
    for p, c in S['DQN']['paths'][:3]:
        print(f"    {c:4d}x | {p}")
    print(f"  OSPF top paths:")
    for p, c in S['OSPF']['paths'][:3]:
        print(f"    {c:4d}x | {p}")
    print(f"  ECMP top paths:")
    for p, c in S['ECMP']['paths'][:3]:
        print(f"    {c:4d}x | {p}")
    print(f"{'='*72}")

    # CSV
    os.makedirs('logs/simulation', exist_ok=True)
    csv_path = f'logs/simulation/{scenario}_{_RUN_TS}_episodes.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[
            'episode','method','path','n_hops','delay_ms',
            'throughput_mbps','loss_pct','fct_s','scenario'])
        w.writeheader()
        for m in methods:
            for i, e in enumerate(R[m], 1):
                w.writerow({
                    'episode': i, 'method': m,
                    'path': ' -> '.join(e['path']),
                    'n_hops': e['n_hops'],
                    'delay_ms': e['total_delay'],
                    'throughput_mbps': e['throughput'],
                    'loss_pct': round(e['total_loss']*100, 4),
                    'fct_s': e['fct'], 'scenario': scenario})
    print(f"  [CSV]  -> {csv_path}")

    # JSON
    json_path = f'logs/simulation/{scenario}_{_RUN_TS}_summary.json'
    sj = {}
    for m, d in S.items():
        sj[m] = dict(d)
        sj[m]['paths'] = [(p,c) for p,c in d['paths']]
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(sj, f, indent=2, ensure_ascii=False)
    print(f"  [JSON] -> {json_path}")

    return S


# ═══════════════════════════════════════════════════════════════
# PLOT
# ═══════════════════════════════════════════════════════════════

def plot_all(data, save_dir):
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available"); return

    N = len(data)
    fig, axes = plt.subplots(4, N, figsize=(5*N, 16))
    if N == 1: axes = [[ax] for ax in axes]
    fig.suptitle('DQN vs OSPF vs ECMP — Simulation', fontsize=14, fontweight='bold', y=0.98)
    C = {'DQN': '#2563eb', 'OSPF': '#dc2626', 'ECMP': '#f59e0b'}
    ms = ['DQN', 'OSPF', 'ECMP']

    for col, (sc, lb, S) in enumerate(data):
        for row, (met, yl, is_pct) in enumerate([
            ('delay','Delay (ms)', False),
            ('throughput','Throughput (Mbps)', False),
            ('loss','Packet Loss (%)', True),
            ('fct','FCT (s)', False),
        ]):
            ax = axes[row][col]
            vs = [S[m][met]['mean'] or 0 for m in ms]
            es = [S[m][met]['ci95'] or 0 for m in ms]
            if is_pct: vs = [v*100 for v in vs]; es = [e*100 for e in es]
            bars = ax.bar(ms, vs, yerr=es, color=[C[m] for m in ms], alpha=0.85, capsize=5, width=0.5)
            for b, v in zip(bars, vs):
                t = f'{v:.2f}%' if is_pct else f'{v:.1f}' if met in ('delay','fct') else f'{v:.2f}'
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(vs)*0.02, t,
                       ha='center', fontsize=8, fontweight='bold')
            if row == 0: ax.set_title(lb, fontsize=10, fontweight='bold')
            ax.set_ylabel(yl, fontsize=9)
            ax.grid(True, axis='y', alpha=0.3)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

    plt.tight_layout(rect=[0,0,1,0.96])
    os.makedirs(save_dir, exist_ok=True)
    p = os.path.join(save_dir, f'paper_dashboard_{_RUN_TS}.png')
    fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [Plot] -> {p}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    os.makedirs('logs/simulation', exist_ok=True)
    os.makedirs('results/simulation', exist_ok=True)
    cfg = load_config()

    print("="*72)
    print("  SIMULATION EVALUATION — Paper Grade")
    print("  Metrics: Delay | Throughput | Packet Loss | FCT [10MB]")
    print("  Methods: DQN vs OSPF vs ECMP")
    print(f"  Config:  config/default.yaml")
    print(f"  Log:     logs/simulation/")
    print("="*72)

    data = []
    for sc, lb in EVAL_SCENARIOS:
        S = compare(sc, lb, cfg, n_episodes=200)
        data.append((sc, lb, S))

    # Final table
    print(f"\n{'='*78}")
    print("  FINAL SUMMARY — DQN vs OSPF Improvement (%)")
    print(f"{'='*78}")
    print(f"  {'Scenario':<24} {'Delay':>10} {'Throughput':>12} {'Loss':>10} {'FCT':>10}")
    print(f"  {'-'*68}")
    for sc, lb, S in data:
        dd = S['DQN']['delay']['mean'] or 0
        do_ = S['OSPF']['delay']['mean'] or 1
        td = S['DQN']['throughput']['mean'] or 0
        to_ = S['OSPF']['throughput']['mean'] or 1
        ld = S['DQN']['loss']['mean'] or 0
        lo = S['OSPF']['loss']['mean'] or 0.001
        fd = S['DQN']['fct']['mean'] or 0
        fo = S['OSPF']['fct']['mean'] or 1
        nm = lb.split(':')[1].strip()[:22]
        print(f"  {nm:<24} {(do_-dd)/do_*100:>+9.1f}% {(td-to_)/to_*100:>+11.1f}% "
              f"{(lo-ld)/max(lo,0.001)*100:>+9.1f}% {(fo-fd)/fo*100:>+9.1f}%")
    print(f"{'='*78}")

    plot_all(data, 'results/simulation')
    print(f"\n  Evaluation hoan thanh!")