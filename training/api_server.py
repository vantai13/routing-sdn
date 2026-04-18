from flask import Flask, jsonify, request
from flask_cors import CORS
import yaml, numpy as np, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from training.evaluate import (
    run_episode_dqn, run_episode_ospf,
    run_episode_ecmp, ospf_select_action
)

app = Flask(__name__)
CORS(app)

def load_config():
    with open('config/default.yaml' , encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_agent(scenario):
    cfg = load_config()
    env = SDNRoutingEnv(cfg, scenario=scenario)
    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n, cfg
    )
    path = f'saved_models/{scenario}_final.pth'
    if not os.path.exists(path):
        path = 'saved_models/normal_final.pth'
    agent.load(path)
    agent.epsilon = 0.0
    return env, agent

# ─────────────────────────────────────────────
# API 1: Topology info
# ─────────────────────────────────────────────
@app.route('/api/dqn/topology')
def get_topology():
    cfg = load_config()
    topo = cfg['topology']
    return jsonify({
        'nodes': topo['nodes'],
        'edges': [
            {
                'from': e[0], 'to': e[1],
                'base_delay': e[2], 'base_bw': e[3]
            }
            for e in topo['edges']
        ],
        'source': topo['source'],
        'destination': topo['destination']
    })

# ─────────────────────────────────────────────
# API 2: Chạy so sánh và trả kết quả
# ─────────────────────────────────────────────
@app.route('/api/dqn/compare')
def compare():
    scenario  = request.args.get('scenario', 'normal')
    n_eps     = int(request.args.get('episodes', 100))

    cfg = load_config()
    env = SDNRoutingEnv(cfg, scenario=scenario)
    env2 = SDNRoutingEnv(cfg, scenario=scenario)

    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n, cfg
    )
    path = f'saved_models/{scenario}_final.pth'
    if not os.path.exists(path):
        path = 'saved_models/normal_final.pth'
    agent.load(path)
    agent.epsilon = 0.0

    dqn_delays, ospf_delays, ecmp_delays = [], [], []
    dqn_paths,  ospf_paths               = [], []

    for i in range(n_eps):
        np.random.seed(i)
        r1 = run_episode_dqn(env, agent)
        np.random.seed(i)
        env2.reset()
        r2 = run_episode_ospf(env2)

        dqn_delays.append(r1['total_delay'])
        ospf_delays.append(r2['total_delay'])
        dqn_paths.append(' → '.join(r1['path']))
        ospf_paths.append(' → '.join(r2['path']))

    from collections import Counter
    dqn_path_counts  = Counter(dqn_paths)
    ospf_path_counts = Counter(ospf_paths)

    return jsonify({
        'scenario': scenario,
        'dqn': {
            'avg_delay': float(np.mean(dqn_delays)),
            'std_delay': float(np.std(dqn_delays)),
            'all_delays': [round(d, 3) for d in dqn_delays],
            'path_counts': dict(dqn_path_counts),
            'most_common': dqn_path_counts.most_common(1)[0][0]
        },
        'ospf': {
            'avg_delay': float(np.mean(ospf_delays)),
            'std_delay': float(np.std(ospf_delays)),
            'all_delays': [round(d, 3) for d in ospf_delays],
            'path_counts': dict(ospf_path_counts),
            'most_common': ospf_path_counts.most_common(1)[0][0]
        },
        'improvement_pct': round(
            (np.mean(ospf_delays) - np.mean(dqn_delays))
            / np.mean(ospf_delays) * 100, 1
        )
    })

# ─────────────────────────────────────────────
# API 3: Một episode live — từng bước một
# ─────────────────────────────────────────────
@app.route('/api/dqn/live_episode')
def live_episode():
    scenario = request.args.get('scenario', 'normal')
    cfg = load_config()
    env = SDNRoutingEnv(cfg, scenario=scenario)
    agent = DQNAgent(
        env.observation_space.shape[0],
        env.action_space.n, cfg
    )
    path = f'saved_models/{scenario}_final.pth'
    if not os.path.exists(path):
        path = 'saved_models/normal_final.pth'
    agent.load(path)
    agent.epsilon = 0.0

    state, _ = env.reset()
    steps = []
    done  = False

    while not done and len(steps) < 10:
        mask   = env.get_valid_action_mask()
        action = agent.select_action(state, mask)

        # Lấy Q-values để hiển thị
        import torch
        with torch.no_grad():
            q_vals = agent.main_net.get_action_values(
                state, agent.device
            ).cpu().numpy()

        next_state, reward, term, trunc, info = env.step(action)
        done = term or trunc

        steps.append({
            'from_node'  : info['prev_node'],
            'to_node'    : info['curr_node'],
            'link_delay' : round(info['link_delay'], 2),
            'queue'      : round(info['next_queue'], 2),
            'reward'     : round(reward, 3),
            'q_values'   : {
                env.topology.nodes[i]: round(float(q_vals[i]), 3)
                for i in range(len(env.topology.nodes))
            },
            'arrived'    : info.get('arrived', False)
        })

        state = next_state

    # Cũng chạy OSPF cùng episode để so sánh
    env2 = SDNRoutingEnv(cfg, scenario=scenario)
    ospf_result = run_episode_ospf(env2)

    # Lấy network state (delay/queue hiện tại)
    network_state = {}
    for link in env.topology.get_all_links():
        s, d = link
        stats = env.simulator.get_link_stats(s, d)
        network_state[f'{s}→{d}'] = {
            'delay': round(stats['delay'], 2),
            'bw'   : round(stats['bw'], 2),
            'queue': round(env.simulator.get_queue_length(d), 2)
        }

    return jsonify({
        'scenario'      : scenario,
        'dqn_steps'     : steps,
        'dqn_total_delay': sum(s['link_delay'] for s in steps),
        'ospf_path'     : ' → '.join(ospf_result['path']),
        'ospf_delay'    : round(ospf_result['total_delay'], 2),
        'network_state' : network_state
    })

# ─────────────────────────────────────────────
# API 4: Training history (từ file log nếu có)
# ─────────────────────────────────────────────
@app.route('/api/dqn/scenarios')
def get_scenarios():
    scenarios = [
        'normal', 'bottleneck_E', 'congestion_top',
        'link_failure_EC', 'high_load'
    ]
    result = []
    for sc in scenarios:
        path = f'saved_models/{sc}_final.pth'
        result.append({
            'id'     : sc,
            'label'  : sc.replace('_', ' ').title(),
            'trained': os.path.exists(path)
        })
    return jsonify(result)

if __name__ == '__main__':
    print("🚀 DQN API Server running at http://localhost:5000")
    app.run(debug=True, port=5001)