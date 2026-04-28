# mn_env/agent_runner.py
"""
AgentRunner — PHASE C + FIX v2: Consistent slot semantics.

NGUYÊN TẮC THIẾT KẾ:
====================
Slot semantics PHẢI GIỐNG nhau giữa training (sdn_env.py) và Mininet.
- Slot 0: utilization (link trực tiếp)
- Slot 1: delay_norm (link trực tiếp) 
- Slot 2: loss_rate (link trực tiếp)
- Slot 3: queue_pressure (link trực tiếp)
- Slot 4: is_valid
- Slot 5: measured_delay_norm (link trực tiếp) ← GIỮ NGUYÊN SEMANTICS

TRUYỀN DOWNSTREAM CONGESTION QUA:
- Group B slot 0 (utilization): inherit switch load cho host links
- Group B slot 5 (measured_delay_norm): HYBRID delay = max(measured, ofp)
- Group C slot 0 (avg_util): max(link_util, downstream_max_util)
- Group C slot 1 (is_congested): 1.0 nếu downstream bị tắc
- Group D (est_delay_to_dst): per-current-node estimation, HYBRID method

KHÁC BIỆT VỚI FIX V1:
- KHÔNG đổi semantics slot 5 thành lookahead
- Thay vào đó: utilization (slot 0) cho host links = switch load
- Group C reflects downstream congestion
- Consistent với training → không cần retrain từ đầu
"""

import os
import heapq
import numpy as np
import torch

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from network.topology import Topology
from network.feature_extractor import FeatureExtractor


_MODEL_CANDIDATES = [
    'saved_models/curriculum_v2_final.pth',
    'saved_models/bottleneck_E_final.pth',
    'saved_models/congestion_top_final.pth',
    'saved_models/normal_final.pth',
]

_FALLBACK_PATH = ['SRC', 'E3', 'C3', 'A3', 'DST']

CONGESTION_THRESHOLD = 0.75


class AgentRunner:
    """Wrapper cho DQN agent + OSPF baseline."""

    def __init__(self, cfg: dict, ryu_url: str = 'http://localhost:8080'):
        self.cfg     = cfg
        self.ryu_url = ryu_url
        self.agent   = None

        topo = Topology(cfg)
        # FIX: Disable EMA smoothing in eval mode (use_ema=False)
        # EMA causes signal degradation over episodes, leading to policy collapse.
        # Raw OFP stats give ground truth for decision making.
        self.fe = FeatureExtractor(cfg, topo, mode='mininet', ryu_url=ryu_url,
                                   use_ema=False)

        self._env = SDNRoutingEnv(cfg, scenario='normal')
        self.fe.set_simulator(self._env.simulator)
        self._delay_prober = None

    def set_delay_prober(self, prober):
        self._delay_prober = prober
        self.fe.set_delay_prober(prober)

    def load_agent(self, model_path: str = None) -> bool:
        env_tmp    = SDNRoutingEnv(self.cfg)
        state_size = env_tmp.observation_space.shape[0]
        action_size = env_tmp.action_space.n

        self.agent = DQNAgent(state_size, action_size, self.cfg)

        candidates = [model_path] if model_path else _MODEL_CANDIDATES
        for path in candidates:
            if not path or not os.path.exists(path):
                continue
            try:
                ckpt = torch.load(path, map_location='cpu', weights_only=False)
                sd   = ckpt['main_net_state']
                keys = [k for k in sd if 'weight' in k and len(sd[k].shape) == 2]
                if keys and sd[keys[0]].shape[1] != state_size:
                    continue
                self.agent.load(path)
                self.agent.epsilon = 0.0
                print(f'[AgentRunner] Loaded: {path}')
                return True
            except Exception as e:
                print(f'[AgentRunner] Skip {path}: {e}')

        print('[AgentRunner] No pretrained model — using random agent')
        self.agent.epsilon = 1.0
        return False

    def refresh_ofp(self):
        self.fe._refresh_cache()

    def get_congestion_summary(self) -> dict:
        """FIX: Thêm SRC→E links vào diagnostic."""
        self.refresh_ofp()
        
        check_links = [
            ('E1', 'C1'), ('E1', 'C2'),
            ('E2', 'C1'), ('E2', 'C2'), ('E2', 'C3'),
            ('E3', 'C3'), ('E3', 'C4'),
        ]
        
        utils = {}
        for src, dst in check_links:
            feat = self.fe.get_link_features(src, dst)
            utils[f'{src}→{dst}'] = feat['utilization']
        
        # FIX: Thêm effective utilization cho SRC→E links
        for edge in ['E1', 'E2', 'E3']:
            feat = self.fe.get_link_features('SRC', edge)
            utils[f'SRC→{edge}'] = feat['utilization']
        
        max_util = max(utils.values()) if utils else 0.0
        congested = [k for k, v in utils.items() if v > CONGESTION_THRESHOLD]
        
        return {
            'max_util': max_util,
            'all_utils': utils,
            'congested_links': congested,
            'has_congestion': len(congested) > 0,
        }

    def dqn(self, env: SDNRoutingEnv) -> list:
        if self.agent is None:
            raise RuntimeError('Gọi load_agent() trước')

        env.reset()
        path, done, steps = [env.current_node], False, 0

        while not done and steps < 15:
            base_state = env._get_observation()
            real_state = _override_neighbor_features(base_state, env, self.fe)
            mask       = env.get_valid_action_mask()
            action     = self.agent.select_action(real_state, mask)

            _, _, term, trunc, info = env.step(action)
            done = term or trunc
            path.append(info['curr_node'])
            steps += 1
            if info.get('arrived') or info['curr_node'] == 'DST':
                break

        return path if path[-1] == 'DST' else _FALLBACK_PATH[:]

    def dqn_with_fallback(self, env: SDNRoutingEnv) -> tuple:
        summary = self.get_congestion_summary()
        if summary['has_congestion']:
            path = self.dqn(env)
            return path, 'DQN'
        else:
            path = self.ospf(env)
            return path, 'OSPF_fallback'

    def ospf(self, env: SDNRoutingEnv) -> list:
        env.reset()
        path, done, steps = [env.current_node], False, 0
        while not done and steps < 15:
            action = _ospf_action(env, env.current_node)
            _, _, term, trunc, info = env.step(action)
            done = term or trunc
            path.append(info['curr_node'])
            steps += 1
            if info.get('arrived'):
                break
        return path if path[-1] == 'DST' else ['SRC', 'E1', 'C1', 'A1', 'DST']


# ══════════════════════════════════════════════════════════════
# Helpers — FIX v2: Consistent slot semantics
# ══════════════════════════════════════════════════════════════

def _override_neighbor_features(base_state, env, fe):
    """
    Override state vector với OFP features thực từ Mininet.
    
    FIX KC4: Group C dùng switch-level load thay vì chỉ outgoing util.
    
    THAY ĐỔI SO VỚI PHIÊN BẢN CŨ:
    - Group C slot 0 (avg_util): max(link_util, downstream_max, switch_load_of_neighbor)
    - Group C slot 1 (is_congested): 1.0 nếu switch_load > 0.75
    - _get_max_downstream_util() giờ xem xét cả incoming traffic
    
    Tại sao thêm switch_load vào Group C slot 0?
    Training env dùng avg_utilization_history() — trả về delay ratio,
    tương quan với utilization qua M/M/1. Khi switch bận (nhiều incoming),
    avg delay tăng → delay ratio tăng → slot 0 tăng.
    
    Trong Mininet, OFP utilization per-link KHÔNG capture switch-level load.
    Ví dụ: C3→A3 util = 0.05 (ít traffic trên link này cụ thể)
    Nhưng A3 đang xử lý 9M total → slot 0 phải cao.
    
    Fix: slot 0 = max(link_util, switch_load_of_next_hop)
    """
    state  = base_state.copy()
    MAX_N  = env.MAX_NEIGHBORS
    F_B    = env.FEATURES_PER_NEIGHBOR_B   # = 6
    F_C    = env.FEATURES_PER_NEIGHBOR_C   # = 2
    off_B  = env._size_A
    off_C  = off_B + MAX_N * F_B
    off_D  = off_C + MAX_N * F_C
    max_d  = env.norm_cfg['max_delay_ms']
 
    neighbors = env.topology.get_neighbors(env.current_node)
 
    for slot, nb in enumerate(neighbors[:MAX_N]):
        feat = fe.get_link_features(env.current_node, nb)
        ob = off_B + slot * F_B
 
        # ═══ Group B: per-neighbor link features (giữ nguyên) ═══
        state[ob + 0] = feat['utilization']
        state[ob + 1] = feat['delay_norm']
        state[ob + 2] = feat['loss_rate']
        state[ob + 3] = float(np.clip(max(0, feat['utilization'] - 0.75) * 4, 0, 1))
        state[ob + 4] = feat['is_valid']
        measured = feat.get('measured_delay_norm', feat['delay_norm'])
        ofp_est  = feat['delay_norm']
        state[ob + 5] = max(measured, ofp_est)
 
        # ═══ Group C: traffic history — FIX KC4: switch-level load ═══
        oc = off_C + slot * F_C
        
        # Downstream max util (CŨ: chỉ outgoing)
        downstream_max = _get_max_downstream_util(nb, env, fe)
        
        # Switch total load (MỚI: cả incoming)
        switch_load = _get_switch_total_load(nb, env, fe)
        
        # slot 0: effective util = max của tất cả signals
        effective_util = max(feat['utilization'], downstream_max, switch_load)
        state[oc + 0] = float(np.clip(effective_util, 0.0, 1.0))
        
        # slot 1: is_congested — dùng switch_load thay vì chỉ downstream
        # FIX: threshold 0.75 nhất quán với training (sdn_env.py)
        state[oc + 1] = 1.0 if switch_load > 0.75 else 0.0
 
    # ═══ Group D: estimated delay to DST — HYBRID (giữ nguyên) ═══
    est_delay_hybrid = _estimate_path_delay_hybrid(env, fe)
    state[off_D] = float(np.clip(est_delay_hybrid / max_d, 0.0, 1.0))
 
    return state



def _get_max_downstream_util(node: str, env, fe) -> float:
    """
    Max utilization trên outgoing links từ node.
    
    THAY ĐỔI: Cũng xem xét switch total load nếu node là switch
    có nhiều incoming traffic.
    
    Ví dụ: node=E1, outgoing = E1→C1 (0.97), E1→C2 (0.05)
    → return 0.97
    
    Ví dụ: node=A3, outgoing = A3→DST (0.25)
    Nhưng incoming: C3→A3 (0.75), C4→A3 (0.80)
    → switch_load = 0.80
    → return max(0.25, 0.80) = 0.80
    """
    # Outgoing (giống cũ)
    max_out = 0.0
    for nb in env.topology.get_neighbors(node):
        feat = fe.get_link_features(node, nb)
        max_out = max(max_out, feat['utilization'])
    
    # Switch total load (MỚI)
    switch_load = _get_switch_total_load(node, env, fe)
    
    return max(max_out, switch_load)

def _get_switch_total_load(node: str, env, fe) -> float:
    """
    Tính TỔNG tải trên switch node — cả incoming lẫn outgoing.
    
    Khác _get_max_downstream_util (chỉ tính outgoing):
    - Switch A3 có traffic từ C3→A3, C4→A3 (incoming) 
      VÀ A3→DST, A3→h_cg3 (outgoing)
    - Tổng tải = max utilization trên TẤT CẢ links qua switch
    
    Ví dụ KC4:
    - C3→A3: congestion stream 4.5M → util ≈ 0.75
    - C4→A3: congestion stream 4.5M + background → util ≈ 0.8
    - A3→DST: background 2M → util ≈ 0.25
    - Max = 0.8 → agent thấy "A3 bận"
    
    Tại sao max thay vì sum/avg?
    Max phản ánh bottleneck: nếu BẤT KỲ port nào trên switch bận,
    switch forwarding pipeline bị ảnh hưởng → tất cả traffic bị chậm.
    """
    max_util = 0.0
    
    # Outgoing links từ node
    for nb in env.topology.get_neighbors(node):
        feat = fe.get_link_features(node, nb)
        max_util = max(max_util, feat['utilization'])
    
    # Incoming links đến node — KEY ADDITION
    # Trong Mininet, congestion traffic ĐẾN switch cũng làm switch bận
    for other_node in env.topology.nodes:
        if node in env.topology.get_neighbors(other_node):
            feat = fe.get_link_features(other_node, node)
            max_util = max(max_util, feat['utilization'])
    
    return max_util


def _estimate_path_delay_hybrid(env, fe) -> float:
    """Ước tính delay từ current_node đến DST dùng HYBRID method."""
    src = env.current_node
    dst = env.topology.destination
    if src == dst:
        return 0.0

    dist = {n: float('inf') for n in env.topology.nodes}
    dist[src] = 0.0
    pq = [(0.0, src)]

    while pq:
        d, node = heapq.heappop(pq)
        if d > dist[node] + 1e-9:
            continue
        if node == dst:
            break
        for nb in env.topology.get_neighbors(node):
            feat = fe.get_link_features(node, nb)
            ofp_delay = feat['delay_norm'] * env.norm_cfg['max_delay_ms']
            measured_delay = feat.get('measured_delay_norm', feat['delay_norm']) \
                           * env.norm_cfg['max_delay_ms']
            link_delay = max(ofp_delay, measured_delay)
            nd = dist[node] + link_delay
            if nd < dist[nb]:
                dist[nb] = nd
                heapq.heappush(pq, (nd, nb))

    return dist[dst]


def _ospf_action(env: SDNRoutingEnv, current_node: str) -> int:
    """Dijkstra trên base_delay tĩnh."""
    topo  = env.topology
    costs = {(s, d): info['base_delay'] for (s, d), info in topo.link_info.items()}
    dist, prev = {n: float('inf') for n in topo.nodes}, {}
    dist[current_node] = 0.0
    pq = [(0.0, current_node)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == topo.destination:
            break
        for v in topo.get_neighbors(u):
            nd = dist[u] + costs.get((u, v), float('inf'))
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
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