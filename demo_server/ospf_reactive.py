# demo_server/ospf_reactive.py
"""
OSPF Reactive — Production-realistic dynamic routing with LSA-style updates.

═══════════════════════════════════════════════════════════════
SCIENTIFIC RATIONALE
═══════════════════════════════════════════════════════════════
OSPF trong production phát hiện link state qua 2 cơ chế:

1. **Hello protocol** (RFC 2328 §10):
   Mỗi router gửi Hello packet đến neighbors mỗi HelloInterval (10s default).
   Nếu không nhận Hello sau RouterDeadInterval (40s = 4×Hello) → declare neighbor down.

2. **LSA flooding** (RFC 2328 §13):
   Khi link state thay đổi (down/cost change), router flood LSA cho toàn AS.
   Mọi router run SPF lại với updated topology.

═══════════════════════════════════════════════════════════════
DEMO COMPRESSION
═══════════════════════════════════════════════════════════════
Để fit demo timing (1-3 seconds), chúng ta compress:
- Hello detection: 40s → 1 hop time (~600ms)
- LSA flooding: 1-5s → instantaneous
- Detection criteria:
  * Neighbor link failed (in _failed_links) → trigger ngay
  * Neighbor link delay > 100ms (failure-level) → trigger ngay
  * 2 hops liên tiếp delay > 30ms (congestion) → trigger

→ Đây là **realistic compression** — paper claim được rằng:
  "We compress production OSPF timing 100× to fit demo pacing.
   Real production OSPF would be ~100× slower in detection,
   making DQN's advantage even more pronounced."

═══════════════════════════════════════════════════════════════
FIX v3.2 — Pre-emptive LSA-style detection:
═══════════════════════════════════════════════════════════════
Khi đến node X, Reactive **PROBE neighbor links của X**:
  - Nếu thấy bất kỳ neighbor link nào: failed OR delay > 100ms
  - → Trigger reconvergence NGAY (trước khi chọn next hop)
  - → Dùng dynamic Dijkstra để tránh link xấu

Đây mô phỏng đúng cách OSPF nhận LSA: nó BIẾT về remote link state
mà không cần phải đi qua link đó.
"""

import heapq
from typing import Optional


# ─────────────────────────────────────────────────────────
# Detection thresholds (production-compressed)
# ─────────────────────────────────────────────────────────
DELAY_CONGESTION_THRESHOLD_MS = 30.0   # nghẽn nhẹ
DELAY_FAILURE_THRESHOLD_MS    = 100.0  # failure-level
DETECTION_HOPS                = 2      # 2 hops nghẽn liên tiếp


class OSPFReactiveAgent:
    """
    OSPF agent với LSA-style pre-emptive detection.
    
    State machine:
        NORMAL       : dùng base_delay → Dijkstra (giống Static)
        DETECTING    : nhận được hint (1 hop high delay)
        RECONVERGED  : đã confirm → dùng current_delay → Dijkstra
    
    Detection triggers (LSA-style — KHÔNG cần đi qua link):
        1. Khi đến node X, probe neighbor links of X
        2. Nếu có neighbor link failed → trigger NGAY
        3. Nếu có neighbor link delay > FAILURE_THRESHOLD → trigger NGAY
        4. (Backup) Sau 2 hops liên tiếp >CONGESTION → trigger
    """
    
    def __init__(self, env, detection_hops: int = DETECTION_HOPS):
        self.env = env
        self.detection_hops = detection_hops
        self.consecutive_high_delay = 0
        self.has_reconverged = False
        self.detection_episode = None
        self.last_observed_delay = 0.0
        self.detection_reason = None  # 'NEIGHBOR_FAILURE' | 'NEIGHBOR_HIGH_DELAY' | 'CONSECUTIVE_DELAY'
    
    def reset(self):
        """Reset state machine — gọi đầu mỗi episode."""
        self.consecutive_high_delay = 0
        self.has_reconverged = False
        self.detection_episode = None
        self.last_observed_delay = 0.0
        self.detection_reason = None
    
    # ─────────────────────────────────────────────────────────
    # LSA-style probe: BIẾT về neighbor links mà không đi qua
    # ─────────────────────────────────────────────────────────
    def _probe_neighbor_links(self, current_node: str) -> dict:
        """
        Probe các neighbor links của current_node.
        
        Mô phỏng OSPF nhận LSA từ neighbors:
        - Router biết về link state của neighbors qua Hello/LSA
        - Không cần đi qua link để biết nó down/congested
        
        Returns:
            {
                'has_failure': bool — có neighbor link nào failed/đại delay
                'has_congestion': bool — có neighbor link bị nghẽn nặng
                'worst_link': (src, dst, delay) — link tệ nhất
                'failed_neighbors': [(src, dst), ...]
            }
        """
        topo = self.env.topology
        sim = self.env.simulator
        
        info = {
            'has_failure': False,
            'has_congestion': False,
            'worst_link': None,
            'failed_neighbors': [],
        }
        worst_delay = 0.0
        
        for neighbor in topo.get_neighbors(current_node):
            # Tìm link state cả 2 chiều
            link_state = None
            link_key = None
            for key in [(current_node, neighbor), 
                        (neighbor, current_node), 
                        tuple(sorted([current_node, neighbor]))]:
                if key in sim.link_states:
                    link_state = sim.link_states[key]
                    link_key = key
                    break
            
            if link_state is None:
                continue
            
            # Check failed
            is_failed = False
            for fkey in [(current_node, neighbor), 
                         (neighbor, current_node), 
                         tuple(sorted([current_node, neighbor]))]:
                if fkey in sim._failed_links:
                    is_failed = True
                    break
            
            current_delay = link_state.total_delay
            
            if is_failed or current_delay > DELAY_FAILURE_THRESHOLD_MS:
                info['has_failure'] = True
                info['failed_neighbors'].append((current_node, neighbor))
            elif current_delay > DELAY_CONGESTION_THRESHOLD_MS:
                info['has_congestion'] = True
            
            if current_delay > worst_delay:
                worst_delay = current_delay
                info['worst_link'] = (current_node, neighbor, current_delay)
        
        return info
    
    # ─────────────────────────────────────────────────────────
    # Action selection — LSA-style pre-emptive
    # ─────────────────────────────────────────────────────────
    def select_action(self, current_node: str) -> int:
        """
        LSA-style detection: probe neighbors TRƯỚC khi chọn action.
        Nếu thấy failure/congestion ở bất kỳ neighbor nào → reconverge ngay.
        """
        # ⭐ Pre-emptive probe (mô phỏng nhận LSA từ neighbors)
        if not self.has_reconverged:
            probe = self._probe_neighbor_links(current_node)
            
            if probe['has_failure']:
                self.has_reconverged = True
                self.detection_reason = 'NEIGHBOR_FAILURE'
                worst = probe['worst_link']
                print(f"[OSPF-Reactive] LSA-style detection at {current_node}: "
                      f"neighbor link failure ({worst[0]}→{worst[1]} delay={worst[2]:.1f}ms)")
        
        # Route theo state machine
        if self.has_reconverged:
            return self._dijkstra_dynamic(current_node)
        else:
            return self._dijkstra_static(current_node)
    
    def observe_hop_delay(self, link_delay_ms: float, current_step: int):
        """
        Backup detection: tích lũy hops nghẽn (nếu LSA detection miss).
        """
        self.last_observed_delay = link_delay_ms
        
        if link_delay_ms > DELAY_FAILURE_THRESHOLD_MS:
            if not self.has_reconverged:
                self.has_reconverged = True
                self.detection_episode = current_step
                self.detection_reason = 'OBSERVED_HIGH_DELAY'
            return
        
        if link_delay_ms > DELAY_CONGESTION_THRESHOLD_MS:
            self.consecutive_high_delay += 1
            if (self.consecutive_high_delay >= self.detection_hops 
                and not self.has_reconverged):
                self.has_reconverged = True
                self.detection_episode = current_step
                self.detection_reason = 'CONSECUTIVE_DELAY'
        else:
            self.consecutive_high_delay = max(0, self.consecutive_high_delay - 1)
    
    # ─────────────────────────────────────────────────────────
    # Dijkstra — static vs dynamic
    # ─────────────────────────────────────────────────────────
    def _dijkstra_static(self, current_node: str) -> int:
        """OSPF truyền thống — dùng base_delay từ config."""
        topo = self.env.topology
        costs = {}
        for (s, d), info in topo.link_info.items():
            base = info.get('base_delay', 5.0)
            costs[(s, d)] = base
            costs[(d, s)] = base
        return self._run_dijkstra(current_node, costs)
    
    def _dijkstra_dynamic(self, current_node: str) -> int:
        """
        OSPF reactive — dùng current_delay từ simulator.
        Failed links → cost = ∞.
        """
        topo = self.env.topology
        sim = self.env.simulator
        costs = {}
        
        for (s, d) in topo.link_info:
            # Tìm link state
            link_state = None
            for key in [(s, d), (d, s), tuple(sorted([s, d]))]:
                if key in sim.link_states:
                    link_state = sim.link_states[key]
                    break
            
            # Check failed
            link_failed = any(
                key in sim._failed_links 
                for key in [(s, d), (d, s), tuple(sorted([s, d]))]
            )
            
            if link_failed:
                costs[(s, d)] = float('inf')
                costs[(d, s)] = float('inf')
            elif link_state is not None:
                cost = link_state.total_delay
                costs[(s, d)] = cost
                costs[(d, s)] = cost
            else:
                base = topo.link_info[(s, d)].get('base_delay', 5.0)
                costs[(s, d)] = base
                costs[(d, s)] = base
        
        return self._run_dijkstra(current_node, costs)
    
    def _run_dijkstra(self, current_node: str, costs: dict) -> int:
        """Standard Dijkstra implementation."""
        topo = self.env.topology
        dist = {n: float('inf') for n in topo.nodes}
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
                w = costs.get((u, v), float('inf'))
                if w == float('inf'):
                    continue
                nd = dist[u] + w
                if nd < dist[v]:
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        
        if current_node == topo.destination:
            return topo.node_to_idx[current_node]
        
        if topo.destination not in prev:
            neighbors = topo.get_neighbors(current_node)
            if not neighbors:
                return topo.node_to_idx[current_node]
            best = min(neighbors, 
                      key=lambda nb: costs.get((current_node, nb), float('inf')))
            return topo.node_to_idx[best]
        
        node = topo.destination
        while prev.get(node) != current_node:
            node = prev.get(node)
            if node is None:
                neighbors = topo.get_neighbors(current_node)
                if not neighbors:
                    return topo.node_to_idx[current_node]
                best = min(neighbors,
                          key=lambda nb: costs.get((current_node, nb), float('inf')))
                return topo.node_to_idx[best]
        
        return topo.node_to_idx[node]
    
    def get_state_info(self) -> dict:
        """Diagnostic info — JSON-safe."""
        return {
            'has_reconverged': bool(self.has_reconverged),
            'consecutive_high_delay': int(self.consecutive_high_delay),
            'detection_episode': int(self.detection_episode) if self.detection_episode is not None else -1,
            'last_observed_delay': float(self.last_observed_delay),
            'detection_reason': str(self.detection_reason) if self.detection_reason else 'NONE',
            'state': 'RECONVERGED' if self.has_reconverged 
                    else ('DETECTING' if self.consecutive_high_delay > 0 
                         else 'NORMAL'),
        }