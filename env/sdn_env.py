# env/sdn_env.py
"""
SDNRoutingEnv — phiên bản v2 với state space thiết kế lại.

State vector mới (~80 chiều) gồm 5 nhóm:
  A. Định vị: visited_mask, hop_count, position, destination, dist_to_dst
  B. Neighbor features: utilization, delay, loss_rate, jitter, trend, is_valid
  C. Traffic history: avg_util, avg_loss, congestion_flag per neighbor
  D. Global estimates: estimated_delay_to_dst, estimated_loss_to_dst
  E. Episode budget: step_progress, remaining_delay_budget

Thay đổi so với v1:
  - raw bw → utilization (λ/μ) — có nghĩa vật lý trực tiếp
  - thêm loss_rate per link trong state
  - thêm jitter per link trong state
  - thêm traffic history (nhóm C) để agent nhận ra pattern
  - thêm global path estimates (nhóm D) — lợi thế hơn OSPF
  - remaining_delay_budget cho phép agent biết còn "quota" bao nhiêu
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
import heapq

from network.topology import Topology
from network.simulator import NetworkSimulator
from env.reward import RewardCalculator


class SDNRoutingEnv(gym.Env):
    """
    Môi trường routing SDN — state space v2.

    Các hằng số thiết kế:
      MAX_NEIGHBORS      : số neighbor slot tối đa trong state
      FEATURES_PER_NEIGHBOR_B: số feature mỗi neighbor (nhóm B)
      HISTORY_FEATURES   : số feature per neighbor từ history (nhóm C)
    """

    metadata = {'render_modes': ['human']}

    MAX_NEIGHBORS           = 5
    FEATURES_PER_NEIGHBOR_B = 6   # util, delay_norm, loss_rate, queue_pressure, is_valid, measured_delay_norm
    FEATURES_PER_NEIGHBOR_C = 2   # avg_util_3step, is_congested
    def __init__(self, config: dict, scenario: str = 'normal'):
        super().__init__()

        self.config   = config
        self.scenario = scenario
        self.norm_cfg = config['normalization']

        self.topology  = Topology(config)
        self.simulator = NetworkSimulator(self.topology, config)
        self.max_steps = config['environment']['max_steps_per_episode']
        self.n_nodes   = self.topology.n_nodes

        self.delay_budget = self.norm_cfg.get('delay_budget_ms', 60.0)

        self.reward_calc = RewardCalculator(config)
        self._episode_progress = 0.0

        # ── Tính state size ────────────────────────────────────────
        # Nhóm A
        self._size_A = (
            self.n_nodes   # visited_mask
            + 1            # hop_count_norm
            + self.n_nodes # position one-hot
            + self.n_nodes # destination one-hot
            + 1            # dist_to_dst_norm
        )
        # Nhóm B: neighbor features hiện tại
        self._size_B = self.MAX_NEIGHBORS * self.FEATURES_PER_NEIGHBOR_B

        # Nhóm C: neighbor history features
        self._size_C = self.MAX_NEIGHBORS * self.FEATURES_PER_NEIGHBOR_C

        # Nhóm D: global path estimates
        self._size_D = 1  # est_delay_to_dst_norm

        # Nhóm E: episode budget
        self._size_E = 2  # step_progress, remaining_budget_norm

        self.state_size = (
            self._size_A + self._size_B + self._size_C
            + self._size_D + self._size_E
        )

        self.observation_space = spaces.Box(
            low  = np.full(self.state_size, -1.0, dtype=np.float32),
            high = np.ones(self.state_size,        dtype=np.float32),
            dtype= np.float32
        )
        self.action_space = spaces.Discrete(self.n_nodes)

        # Precompute shortest paths (Dijkstra ngược từ DST)
        self._precompute_shortest_paths()

        # Episode state
        self.current_node   = None
        self.visited_nodes  = set()
        self.step_count     = 0
        self.path_taken     = []
        self.total_delay    = 0.0
        self.total_loss     = 0.0   # thêm mới: track cumulative loss

        n_links = len(self.topology.get_all_links())
        print(f"[Env v2] {self.n_nodes} nodes, {n_links} links")
        print(f"[Env v2] State: {self.state_size}D "
              f"(A={self._size_A}, B={self._size_B}, "
              f"C={self._size_C}, D={self._size_D}, E={self._size_E})")
        print(f"[Env v2] Action space: {self.n_nodes}")

    # ══════════════════════════════════════════════════════════════
    # Precompute shortest paths
    # ══════════════════════════════════════════════════════════════

    def _precompute_shortest_paths(self):
        """
        Dijkstra ngược từ DST để có dist(node, DST) dùng trong state.

        Giống v1 nhưng precompute cả estimated_loss path để dùng
        trong nhóm D của state.
        """
        dst  = self.topology.destination
        nodes = self.topology.nodes

        # ── Shortest delay path ──
        dist = {n: float('inf') for n in nodes}
        dist[dst] = 0.0
        pq = [(0.0, dst)]

        reverse_adj = {n: [] for n in nodes}
        for (src, tgt), info in self.topology.link_info.items():
            reverse_adj[tgt].append((src, info['base_delay']))

        while pq:
            d, node = heapq.heappop(pq)
            if d > dist[node]:
                continue
            for nb, w in reverse_adj[node]:
                nd = dist[node] + w
                if nd < dist[nb]:
                    dist[nb] = nd
                    heapq.heappush(pq, (nd, nb))

        max_dist = max(d for d in dist.values() if d != float('inf'))
        if max_dist == 0:
            max_dist = 1.0

        self.dist_to_dst_raw  = dist
        self.dist_to_dst_norm = {
            n: (d / max_dist if d != float('inf') else 1.0)
            for n, d in dist.items()
        }

    # ══════════════════════════════════════════════════════════════
    # Gymnasium interface
    # ══════════════════════════════════════════════════════════════

    def set_episode_progress(self, progress: float):
        self._episode_progress = float(np.clip(progress, 0.0, 1.0))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.simulator.inject_traffic(self.scenario)
        self._recompute_dynamic_distances()  #  để cập nhật dist_to_dst sau khi inject traffic

        self.current_node  = self.topology.source
        self.visited_nodes = {self.current_node}
        self.step_count    = 0
        self.path_taken    = [self.current_node]
        self.total_delay   = 0.0
        self.total_loss    = 0.0
        self.path_utils    = []   # MỚI: track utilization của từng link đã đi

        obs  = self._get_observation()
        info = {'current_node': self.current_node, 'path': self.path_taken.copy()}
        return obs, info

    def step(self, action: int):
        self.step_count += 1
        next_node = self.topology.idx_to_node(action)

        valid_neighbors = self.topology.get_neighbors(self.current_node)
        if next_node not in valid_neighbors:
            obs = self._get_observation()
            return obs, -5.0, False, False, {
                'error': 'invalid_action',
                'prev_node': self.current_node,
                'curr_node': self.current_node,
                'link_delay': 0.0,
                'next_queue': 0.0,
                'link_loss': 0.0,
                'link_jitter': 0.0,
                'arrived': False, 'loop': False, 'timeout': False,
                'step': self.step_count,
                'path': self.path_taken.copy(),
                'total_delay': self.total_delay,
            }

        # Lấy đầy đủ link metrics từ simulator mới
        link_stats   = self.simulator.get_link_stats(self.current_node, next_node)
        link_delay   = link_stats['delay']
        link_loss    = self.simulator.get_link_loss_rate(self.current_node, next_node)
        link_jitter  = self.simulator.get_link_jitter(self.current_node, next_node)
        next_queue   = self.simulator.get_queue_length(next_node)
        link_util    = self.simulator.get_link_utilization(self.current_node, next_node)  # MỚI

        prev_node        = self.current_node
        prev_dist_to_dst = self.dist_to_dst_raw.get(self.current_node, float('inf'))

        self.current_node  = next_node
        self.total_delay  += link_delay
        self.total_loss    = max(self.total_loss, link_loss)  # worst-case loss on path
        self.path_taken.append(self.current_node)
        self.path_utils.append(link_util)   # MỚI: lưu utilization step này

        curr_dist_to_dst = self.dist_to_dst_raw.get(self.current_node, float('inf'))

        arrived  = (self.current_node == self.topology.destination)
        loop     = (self.current_node in self.visited_nodes) and not arrived
        timeout  = (self.step_count >= self.max_steps)

        self.visited_nodes.add(self.current_node)

        terminated = arrived or loop
        truncated  = timeout and not terminated

        # Tính avg utilization trên toàn path đã đi (bao gồm step hiện tại)
        avg_path_util = float(np.mean(self.path_utils)) if self.path_utils else 0.0

        # Tính reward với đầy đủ metric
        reward = self.reward_calc.compute(
            link_delay       = link_delay,
            link_loss_rate   = link_loss,
            link_jitter      = link_jitter,
            next_queue       = next_queue,
            arrived          = arrived,
            loop             = loop,
            timeout          = timeout,
            total_delay      = self.total_delay,
            total_loss_rate  = self.total_loss,
            n_hops           = self.step_count,
            prev_dist_to_dst = prev_dist_to_dst,
            curr_dist_to_dst = curr_dist_to_dst,
            episode_progress = self._episode_progress,
            delay_budget     = self.delay_budget,
            link_utilization = link_util,      # MỚI
            avg_path_util    = avg_path_util,   # MỚI
        )

        self.simulator.step_time()
        if self.step_count % 3 == 0:  # Recompute mỗi 3 steps để tránh overhead
            self._recompute_dynamic_distances()
        obs = self._get_observation()

        info = {
            'prev_node'      : prev_node,
            'curr_node'      : self.current_node,
            'link_delay'     : link_delay,
            'link_loss'      : link_loss,
            'link_jitter'    : link_jitter,
            'next_queue'     : next_queue,
            'link_util'      : link_util,        # MỚI
            'avg_path_util'  : avg_path_util,    # MỚI
            'arrived'        : arrived,
            'loop'           : loop,
            'timeout'        : timeout,
            'step'           : self.step_count,
            'path'           : self.path_taken.copy(),
            'total_delay'    : self.total_delay,
            'total_loss'     : self.total_loss,
            'dist_to_dst'    : curr_dist_to_dst,
            'prev_dist_to_dst': prev_dist_to_dst,
        }
        return obs, reward, terminated, truncated, info

    # ══════════════════════════════════════════════════════════════
    # State construction — trung tâm của thiết kế mới
    # ══════════════════════════════════════════════════════════════

    def _get_observation(self) -> np.ndarray:
        """
        Xây dựng state vector 80D từ 5 nhóm.

        Mỗi feature đều được normalize về [-1, 1] hoặc [0, 1].
        Tại sao normalize? Neural network học tốt hơn khi input
        cùng scale — tránh gradient vanishing/exploding.
        """
        norm = self.norm_cfg

        # ══ Nhóm A: Định vị ══════════════════════════════════════
        visited_mask = np.zeros(self.n_nodes, dtype=np.float32)
        for node in self.visited_nodes:
            visited_mask[self.topology.node_idx(node)] = 1.0

        hop_norm = np.array(
            [self.step_count / self.max_steps], dtype=np.float32
        )

        position = np.zeros(self.n_nodes, dtype=np.float32)
        position[self.topology.node_idx(self.current_node)] = 1.0

        destination = np.zeros(self.n_nodes, dtype=np.float32)
        destination[self.topology.node_idx(self.topology.destination)] = 1.0

        dist_norm = np.array(
            [self.dist_to_dst_norm.get(self.current_node, 1.0)],
            dtype=np.float32
        )

        part_A = np.concatenate([
            visited_mask, hop_norm, position, destination, dist_norm
        ])

        # ══ Nhóm B: Neighbor features hiện tại ══════════════════
        # Mỗi slot: [utilization, delay_norm, loss_rate, jitter_norm, trend_norm, is_valid]
        actual_neighbors = self.topology.get_neighbors(self.current_node)
        part_B = np.zeros(self._size_B, dtype=np.float32)

        for slot, neighbor in enumerate(actual_neighbors[:self.MAX_NEIGHBORS]):
            off = slot * self.FEATURES_PER_NEIGHBOR_B

            utilization = self.simulator.get_link_utilization(
                self.current_node, neighbor
            )
            stats = self.simulator.get_link_stats(self.current_node, neighbor)
            delay_norm = float(np.clip(
                stats['delay'] / norm['max_delay_ms'], 0.0, 1.0
            ))
            loss_rate = self.simulator.get_link_loss_rate(
                self.current_node, neighbor
            )
            # queue_pressure: mức độ vượt ngưỡng 0.75 utilization
            # Đây là proxy cho queue buildup — đo được từ OFP byte counter
            # Range [0, 0.25+], clip về [0, 1]
            queue_pressure = float(np.clip(
                max(0.0, utilization - 0.75) * 4.0, 0.0, 1.0
            ))

            # MỚI: Measured delay — delay đo thật
            measured_delay = self.simulator.get_link_measured_delay(
                self.current_node, neighbor
            )
            measured_delay_norm = float(np.clip(
                measured_delay / norm['max_delay_ms'], 0.0, 1.0
            ))

            part_B[off + 0] = utilization
            part_B[off + 1] = delay_norm
            part_B[off + 2] = loss_rate
            part_B[off + 3] = queue_pressure
            part_B[off + 4] = 1.0  # is_valid
            part_B[off + 5] = measured_delay_norm  # MỚI


        # ══ Nhóm C: Traffic history per neighbor ═════════════════
        # Mỗi slot: [avg_util_hist, avg_loss_hist, congestion_flag]
        part_C = np.zeros(self._size_C, dtype=np.float32)

        for slot, neighbor in enumerate(actual_neighbors[:self.MAX_NEIGHBORS]):
            off = slot * self.FEATURES_PER_NEIGHBOR_C

            avg_util = self.simulator.get_avg_utilization_history(
                self.current_node, neighbor, window=3
            )
            # is_congested: threshold đơn giản, không phụ thuộc M/M/1 dynamics
            # 1.0 nếu avg utilization vượt 75%, 0.0 nếu không
            # Đây là feature đo được: utilization tính từ OFP byte counter
            is_congested = 1.0 if avg_util > 0.75 else 0.0

            part_C[off + 0] = float(np.clip(avg_util, 0.0, 1.0))
            part_C[off + 1] = is_congested

        # ══ Nhóm D: Global path estimates ════════════════════════
        # Ước tính delay và loss từ vị trí hiện tại đến DST
        # dùng current link stats (khác OSPF dùng static base_delay)
        est_delay, _ = self._estimate_path_to_dst()
        max_d = norm['max_delay_ms']
        part_D = np.array([
            float(np.clip(est_delay / max_d, 0.0, 1.0)),
        ], dtype=np.float32)

        # ══ Nhóm E: Episode budget ════════════════════════════════
        step_progress = self.step_count / self.max_steps
        remaining_budget = max(
            0.0,
            (self.delay_budget - self.total_delay) / self.delay_budget
        )
        part_E = np.array(
            [step_progress, remaining_budget], dtype=np.float32
        )

        obs = np.concatenate([part_A, part_B, part_C, part_D, part_E])
        return obs.astype(np.float32)

    def _estimate_path_to_dst(self) -> tuple:
        """
        Ước tính (delay, loss) từ current_node đến DST dùng current stats.

        Đây là lợi thế chính của DQN so với OSPF:
        - OSPF dùng base_delay (tĩnh, không biết congestion)
        - DQN dùng current stats (động, biết congestion hiện tại)

        Implement Dijkstra nhanh trên current_stats.
        Gọi mỗi step → cần nhanh. Với 14 node và ~25 link,
        Dijkstra chạy trong microseconds, hoàn toàn chấp nhận được.
        """
        src = self.current_node
        dst = self.topology.destination

        if src == dst:
            return 0.0, 0.0

        dist  = {n: float('inf') for n in self.topology.nodes}
        loss  = {n: 0.0          for n in self.topology.nodes}
        dist[src] = 0.0
        pq = [(0.0, src)]

        while pq:
            d, node = heapq.heappop(pq)
            if d > dist[node] + 1e-9:
                continue
            if node == dst:
                break
            for nb in self.topology.get_neighbors(node):
                stats    = self.simulator.get_link_stats(node, nb)
                nb_loss  = self.simulator.get_link_loss_rate(node, nb)
                nd = dist[node] + stats['delay']
                if nd < dist[nb]:
                    dist[nb] = nd
                    loss[nb] = max(loss[node], nb_loss)
                    heapq.heappush(pq, (nd, nb))

        return dist[dst], loss[dst]
    
    def _recompute_dynamic_distances(self):
        """Tính lại dist_to_dst dùng current link stats sau khi inject traffic."""
        dst = self.topology.destination
        dist = {n: float('inf') for n in self.topology.nodes}
        dist[dst] = 0.0
        pq = [(0.0, dst)]
        reverse_adj = {n: [] for n in self.topology.nodes}
        for (src, tgt) in self.topology.link_info:
            stats = self.simulator.get_link_stats(src, tgt)
            reverse_adj[tgt].append((src, stats['delay']))  # dùng current delay!
        while pq:
            d, node = heapq.heappop(pq)
            if d > dist[node]: continue
            for nb, w in reverse_adj[node]:
                nd = dist[node] + w
                if nd < dist[nb]:
                    dist[nb] = nd
                    heapq.heappush(pq, (nd, nb))
        max_d = max(d for d in dist.values() if d != float('inf')) or 1.0
        self.dist_to_dst_raw = dist
        self.dist_to_dst_norm = {
            n: (d / max_d if d != float('inf') else 1.0)
            for n, d in dist.items()
        }


    # ══════════════════════════════════════════════════════════════
    # Action mask
    # ══════════════════════════════════════════════════════════════

    def get_valid_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_nodes, dtype=bool)
        for idx in self.topology.get_neighbor_indices(self.current_node):
            mask[idx] = True
        return mask

    def render(self, mode='human'):
        path_str = ' → '.join(self.path_taken)
        print(f"  Path: {path_str} | "
              f"Delay: {self.total_delay:.2f}ms | "
              f"Loss: {self.total_loss:.3f} | "
              f"Step: {self.step_count}")
        