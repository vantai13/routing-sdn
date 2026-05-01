# demo_server/orchestrator.py
"""
DemoOrchestrator — chạy 3 methods parallel trên cùng network state.

═══════════════════════════════════════════════════════════════
FIX v3.1 — Comprehensive fixes:
═══════════════════════════════════════════════════════════════
1. Snapshot AFTER scenario applied (not before)
2. JSON serialization safe (cast numpy.bool_ → bool, None → 0)
3. STRONGER scenario delays để DQN buộc phải tránh
4. observation_refresh sau apply_scenario để DQN "nhìn thấy" congestion
"""

import time
import copy
import heapq
from typing import Callable, Optional

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from training.evaluate import ospf_dijkstra_action
from demo_server.ospf_reactive import OSPFReactiveAgent


# ══════════════════════════════════════════════════════════════
# JSON serialization helpers — fix numpy.bool_ / None issues
# ══════════════════════════════════════════════════════════════

def _safe_bool(v) -> bool:
    """Cast bất kỳ truthy/falsy value thành Python bool (tránh numpy.bool_)."""
    return bool(v)


def _safe_int(v, default: int = 0) -> int:
    """Cast về Python int, None → default."""
    if v is None:
        return default
    return int(v)


def _safe_float(v, default: float = 0.0) -> float:
    if v is None:
        return default
    return float(v)


def _sanitize_method_state(state: dict) -> dict:
    """Sanitize tất cả values trong method_state để JSON-safe."""
    if state is None:
        return None
    safe = {}
    for k, v in state.items():
        if v is None:
            safe[k] = None
        elif isinstance(v, bool):
            safe[k] = bool(v)
        elif hasattr(v, 'item'):  # numpy scalar
            safe[k] = v.item()
        elif isinstance(v, (int, float, str)):
            safe[k] = v
        else:
            safe[k] = str(v)
    return safe


# ══════════════════════════════════════════════════════════════
# Scenario definitions — DELAYS MẠNH HƠN để DQN buộc tránh
# ══════════════════════════════════════════════════════════════
SCENARIOS = {
    "normal": {
        "description": "Baseline traffic, no failures",
        "traffic_intensity": 0.3,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [],
        "absolute_delays": {},  # Override absolute, không multiply
        "narrative": "Tình huống bình thường — 3 methods nên cho kết quả tương đương",
    },
    "bottleneck_E": {
        "description": "Heavy congestion on E1-C1, E1-C2 links",
        "traffic_intensity": 0.6,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [],
        # ⭐ Dùng absolute delays (lớn hơn nhiều) thay vì multiplier
        "absolute_delays": {
            ("E1", "C1"): 80.0,   # 80ms — RẤT chậm
            ("E1", "C2"): 60.0,   # 60ms
        },
        "absolute_losses": {
            ("E1", "C1"): 0.4,
            ("E1", "C2"): 0.3,
        },
        "absolute_utilization": {
            ("E1", "C1"): 0.95,
            ("E1", "C2"): 0.90,
        },
        "narrative": "Bottleneck E1: links E1-C1 (80ms), E1-C2 (60ms) nghẽn nặng. DQN nên detour qua E2/E3.",
    },
    "congestion_top": {
        "description": "Heavy congestion on Core layer (C1)",
        "traffic_intensity": 0.7,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [],
        "absolute_delays": {
            ("C1", "A1"): 100.0,
            ("C1", "A2"): 100.0,
            ("E1", "C1"): 70.0,
        },
        "absolute_losses": {
            ("C1", "A1"): 0.35,
            ("C1", "A2"): 0.35,
        },
        "absolute_utilization": {
            ("C1", "A1"): 0.95,
            ("C1", "A2"): 0.95,
            ("E1", "C1"): 0.90,
        },
        "narrative": "Core C1 quá tải (100ms). DQN phải route qua C2/C3/C4.",
    },
    "link_failure_EC": {
        "description": "E1-C1 link DOWN — must reroute",
        "traffic_intensity": 0.4,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [("E1", "C1")],
        "absolute_delays": {},
        "narrative": "Link E1-C1 FAIL (delay=500ms, loss=99%). OSPF Static stuck. DQN tránh ngay.",
    },
    "link_failure_CA": {
        "description": "C1-A1 link DOWN",
        "traffic_intensity": 0.4,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [("C1", "A1")],
        "absolute_delays": {},
        "narrative": "Link C1-A1 fail. Force rerouting at aggregation layer.",
    },
    "multi_failure": {
        "description": "Multiple link failures + congestion",
        "traffic_intensity": 0.5,
        "delay_multipliers": {},
        "loss_multipliers": {},
        "failed_links": [("E1", "C1"), ("C2", "A2")],
        "absolute_delays": {
            ("E2", "C2"): 50.0,
        },
        "narrative": "Worst case: 2 link FAILS + 1 link nghẽn (50ms).",
    },
}


# ══════════════════════════════════════════════════════════════
# Snapshot helpers
# ══════════════════════════════════════════════════════════════

def _snap(env) -> dict:
    """Chụp toàn bộ network state SAU khi đã apply scenario."""
    sim = env.simulator
    state = {}
    for link, ls in sim.link_states.items():
        state[link] = {
            'traffic_rate'    : float(ls.traffic_rate),
            'total_delay'     : float(ls.total_delay),
            'utilization'     : float(ls.utilization),
            'packet_loss_rate': float(ls.packet_loss_rate),
            'queuing_delay'   : float(ls.queuing_delay),
        }
    state['__queues']       = dict(sim.queue_lengths)
    state['__dist_raw']     = dict(env.dist_to_dst_raw)
    state['__dist_norm']    = dict(env.dist_to_dst_norm)
    state['__failed_links'] = set(sim._failed_links)
    return state


def _restore(env, snap: dict):
    """Khôi phục env về snapshot — including failed_links."""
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
    sim._failed_links    = set(snap['__failed_links'])

    # Reset episode vars
    env.current_node    = env.topology.source
    env.visited_nodes   = {env.current_node}
    env.step_count      = 0
    env.path_taken      = [env.current_node]
    env.total_delay     = 0.0
    env.total_loss      = 0.0
    env.path_utils      = []
    env._episode_progress = 0.5


# ══════════════════════════════════════════════════════════════
# DemoOrchestrator
# ══════════════════════════════════════════════════════════════

class DemoOrchestrator:

    def __init__(self, cfg: dict, dqn_agent: DQNAgent):
        self.cfg = cfg
        self.dqn_agent = dqn_agent
        self.dqn_agent.epsilon = 0.0

    # ──────────────────────────────────────────────────────────
    # Scenario injection
    # ──────────────────────────────────────────────────────────

    def _apply_scenario(self, scenario_name: str, env: SDNRoutingEnv) -> dict:
        """Inject scenario REAL vào simulator LinkState objects."""
        if scenario_name not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario_name}")

        scenario = SCENARIOS[scenario_name]
        sim = env.simulator
        affected_links = []

        def find_link_key(src, dst):
            for candidate in [(src, dst), (dst, src), tuple(sorted([src, dst]))]:
                if candidate in sim.link_states:
                    return candidate
            return None

        # 1. Failed links — CRITICAL: also update env.dist_to_dst để DQN nhận biết
        for (src, dst) in scenario.get("failed_links", []):
            link_key = find_link_key(src, dst)
            if link_key is not None:
                ls = sim.link_states[link_key]
                ls.total_delay = 500.0
                if hasattr(ls, 'base_delay'):
                    ls.queuing_delay = max(0.0, 500.0 - ls.base_delay)
                else:
                    ls.queuing_delay = 495.0
                ls.utilization = 1.0
                ls.packet_loss_rate = 0.99
                if hasattr(ls, 'bandwidth'):
                    ls.traffic_rate = ls.bandwidth * 5.0
                sim._failed_links.add(link_key)
                affected_links.append({
                    "src": str(src), "dst": str(dst),
                    "type": "FAILED",
                    "delay_ms": 500.0,
                    "loss_rate": 0.99,
                })
                print(f"[Scenario] FAILED link {link_key}: delay=500ms, loss=99%")

        # 2. Absolute delays (override total_delay directly)
        for (src, dst), delay_ms in scenario.get("absolute_delays", {}).items():
            link_key = find_link_key(src, dst)
            if link_key is not None:
                ls = sim.link_states[link_key]
                base = ls.base_delay if hasattr(ls, 'base_delay') else 5.0
                ls.total_delay = delay_ms
                ls.queuing_delay = max(0.0, delay_ms - base)
                affected_links.append({
                    "src": str(src), "dst": str(dst),
                    "type": "CONGESTED",
                    "delay_ms": float(delay_ms),
                })
                print(f"[Scenario] CONGESTED link {link_key}: delay={delay_ms:.1f}ms (absolute)")

        # 3. Absolute utilization
        for (src, dst), util in scenario.get("absolute_utilization", {}).items():
            link_key = find_link_key(src, dst)
            if link_key is not None:
                ls = sim.link_states[link_key]
                ls.utilization = float(util)
                if hasattr(ls, 'bandwidth'):
                    ls.traffic_rate = ls.bandwidth * util

        # 4. Absolute losses
        for (src, dst), loss in scenario.get("absolute_losses", {}).items():
            link_key = find_link_key(src, dst)
            if link_key is not None:
                ls = sim.link_states[link_key]
                ls.packet_loss_rate = float(loss)

        # 5. ⭐ CRITICAL: Update env.dist_to_dst để DQN's distance feature reflect scenario
        # Recompute Dijkstra distance using current total_delay (which now reflects congestion)
        try:
            self._refresh_dist_to_dst(env)
        except Exception as e:
            print(f"[Scenario] Warning: dist_to_dst refresh skipped: {e}")

        return {
            "name": scenario_name,
            "description": scenario["description"],
            "narrative": scenario["narrative"],
            "affected_links": affected_links,
            "traffic_intensity": float(scenario.get("traffic_intensity", 0.5)),
        }

    def _refresh_dist_to_dst(self, env):
        """
        Recompute env.dist_to_dst dùng total_delay hiện tại (đã có scenario).
        Điều này quan trọng vì DQN's state có thể chứa distance feature.
        """
        topo = env.topology
        dst = topo.destination
        sim = env.simulator

        # Build cost matrix from current link states
        costs = {}
        for (s, d), ls in sim.link_states.items():
            # Bidirectional
            costs[(s, d)] = ls.total_delay
            costs[(d, s)] = ls.total_delay

        # Dijkstra from all nodes to dst
        for node in topo.nodes:
            if node == dst:
                env.dist_to_dst_raw[node] = 0.0
                env.dist_to_dst_norm[node] = 0.0
                continue
            dist = self._dijkstra_distance(node, dst, topo, costs)
            env.dist_to_dst_raw[node] = dist
            # Normalize by max possible distance (heuristic)
            env.dist_to_dst_norm[node] = min(1.0, dist / 200.0)

    def _dijkstra_distance(self, src, dst, topo, costs):
        dist = {n: float('inf') for n in topo.nodes}
        dist[src] = 0.0
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u == dst:
                return d
            for v in topo.get_neighbors(u):
                w = costs.get((u, v), float('inf'))
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return dist[dst] if dist[dst] != float('inf') else 999.0

    # ──────────────────────────────────────────────────────────
    # Main entry
    # ──────────────────────────────────────────────────────────

    def run_scenario(self, scenario: str,
                     emit_callback: Optional[Callable] = None,
                     hop_delay_seconds: float = 0.6) -> dict:

        env = SDNRoutingEnv(self.cfg, scenario=scenario)
        env.reset()

        # ⭐ APPLY SCENARIO FIRST
        scenario_info = self._apply_scenario(scenario, env)

        # ⭐ SNAPSHOT AFTER scenario
        snapshot = _snap(env)

        print(f"[Demo] Snapshot: {len(snapshot['__failed_links'])} failed, "
              f"{len(scenario_info['affected_links'])} affected links")

        # Reset episode-level state
        env.current_node    = env.topology.source
        env.visited_nodes   = {env.current_node}
        env.step_count      = 0
        env.path_taken      = [env.current_node]
        env.total_delay     = 0.0
        env.total_loss      = 0.0
        env.path_utils      = []

        if emit_callback:
            emit_callback('scenario_applied', {
                'scenario': str(scenario),
                'info': scenario_info,
            })
            emit_callback('scenario_started', {
                'scenario': str(scenario),
                'description': scenario_info['description'],
                'narrative': scenario_info['narrative'],
                'network_state': self._extract_network_state(env),
            })

        results = {}

        # ── Method 1: DQN ─────────────────────────────────────
        _restore(env, snapshot)
        results['dqn'] = self._run_method(
            env, 'DQN', self._dqn_action_fn(),
            emit_callback, hop_delay_seconds,
        )

        # ── Method 2: Static OSPF ─────────────────────────────
        _restore(env, snapshot)
        results['ospf_static'] = self._run_method(
            env, 'OSPF_Static', self._ospf_static_action_fn(),
            emit_callback, hop_delay_seconds,
        )

        # ── Method 3: Reactive OSPF ───────────────────────────
        _restore(env, snapshot)
        ospf_reactive = OSPFReactiveAgent(env)
        ospf_reactive.reset()
        results['ospf_reactive'] = self._run_method(
            env, 'OSPF_Reactive',
            self._ospf_reactive_action_fn(ospf_reactive),
            emit_callback, hop_delay_seconds,
            method_state_provider=lambda: ospf_reactive.get_state_info(),
        )

        results['scenario'] = str(scenario)
        results['comparison'] = self._compute_comparison(results)

        if emit_callback:
            emit_callback('scenario_completed', results)

        return results

    # ──────────────────────────────────────────────────────────
    # Method runner — JSON-safe emit
    # ──────────────────────────────────────────────────────────

    def _run_method(self, env, method_name: str,
                    action_fn: Callable,
                    emit_callback: Optional[Callable],
                    hop_delay: float,
                    method_state_provider: Optional[Callable] = None) -> dict:
        path = [env.current_node]
        delays, losses, utils, bws = [], [], [], []
        done = False
        steps = 0
        start_time = time.time()

        if emit_callback:
            emit_callback('method_started', {
                'method': str(method_name),
                'start_node': str(env.current_node),
            })

        original_step_time = env.simulator.step_time
        env.simulator.step_time = lambda: None

        try:
            state = env._get_observation()
            while not done and steps < env.max_steps:
                prev_node = env.current_node
                mask = env.get_valid_action_mask()
                action = action_fn(env, state, mask)

                state, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                steps += 1

                curr_node = info['curr_node']
                link_delay = float(info['link_delay'])
                link_loss = float(info.get('link_loss', 0.0))

                path.append(curr_node)
                delays.append(link_delay)
                losses.append(link_loss)

                ls = (env.simulator.link_states.get((prev_node, curr_node))
                      or env.simulator.link_states.get((curr_node, prev_node)))
                bw = env.topology.link_info.get(
                    (prev_node, curr_node), {}
                ).get('base_bw', 100.0)
                util = float(ls.utilization) if ls else 0.0
                utils.append(util)
                bws.append(float(bw) * (1.0 - min(util, 0.99)))

                # ⭐ JSON-safe: cast numpy.bool_ → Python bool
                link_key_fwd = (prev_node, curr_node)
                link_key_rev = (curr_node, prev_node)
                is_failed = _safe_bool(
                    link_key_fwd in env.simulator._failed_links
                    or link_key_rev in env.simulator._failed_links
                )
                is_congested = _safe_bool(link_delay > 20.0)

                if method_state_provider and hasattr(action_fn, '__self__'):
                    agent = action_fn.__self__
                    if isinstance(agent, OSPFReactiveAgent):
                        agent.observe_hop_delay(link_delay, steps)

                if emit_callback:
                    raw_state = method_state_provider() if method_state_provider else None
                    safe_state = _sanitize_method_state(raw_state)

                    emit_callback('method_hop', {
                        'method'          : str(method_name),
                        'step'            : int(steps),
                        'from_node'       : str(prev_node),
                        'to_node'         : str(curr_node),
                        'link_delay'      : round(link_delay, 2),
                        'link_loss'       : round(link_loss, 4),
                        'link_utilization': round(util, 3),
                        'cumulative_delay': round(float(sum(delays)), 2),
                        'is_failed_link'  : is_failed,
                        'is_congested'    : is_congested,
                        'arrived'         : _safe_bool(info.get('arrived', False)),
                        'method_state'    : safe_state,
                    })

                time.sleep(hop_delay)

                if info.get('arrived') or info.get('loop'):
                    break
        finally:
            env.simulator.step_time = original_step_time

        elapsed_time = time.time() - start_time
        total_delay = float(sum(delays))
        throughput = float(min(bws)) if bws else 0.0

        prob_success = 1.0
        for l in losses:
            prob_success *= (1.0 - l)
        total_loss = float(1.0 - prob_success)

        result = {
            'method'           : str(method_name),
            'path'             : [str(n) for n in path],
            'path_str'         : ' → '.join(str(n) for n in path),
            'n_hops'           : int(len(delays)),
            'total_delay'      : round(total_delay, 3),
            'throughput'       : round(throughput, 3),
            'total_loss'       : round(total_loss, 4),
            'arrived'          : _safe_bool(path[-1] == env.topology.destination),
            'wall_time_seconds': round(elapsed_time, 3),
        }

        if emit_callback:
            emit_callback('method_completed', result)

        return result

    # ──────────────────────────────────────────────────────────
    # Action factories
    # ──────────────────────────────────────────────────────────

    def _dqn_action_fn(self):
        def fn(env, state, mask):
            return self.dqn_agent.select_action(state, mask)
        return fn

    def _ospf_static_action_fn(self):
        def fn(env, state, mask):
            return ospf_dijkstra_action(env, env.current_node)
        return fn

    def _ospf_reactive_action_fn(self, agent: OSPFReactiveAgent):
        def fn(env, state, mask):
            return agent.select_action(env.current_node)
        fn.__self__ = agent
        return fn

    # ──────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────

    def _extract_network_state(self, env) -> dict:
        state = {}
        for (src, dst), ls in env.simulator.link_states.items():
            state[f'{src}->{dst}'] = {
                'delay'      : round(float(ls.total_delay), 2),
                'utilization': round(float(ls.utilization), 3),
                'loss'       : round(float(ls.packet_loss_rate), 4),
                'is_failed'  : _safe_bool(
                    (src, dst) in env.simulator._failed_links
                    or (dst, src) in env.simulator._failed_links
                ),
            }
        return state

    def _compute_comparison(self, results: dict) -> dict:
        dqn = results.get('dqn', {})
        ospf_s = results.get('ospf_static', {})
        ospf_r = results.get('ospf_reactive', {})

        comparison = {
            'dqn_path'          : str(dqn.get('path_str', '')),
            'ospf_static_path'  : str(ospf_s.get('path_str', '')),
            'ospf_reactive_path': str(ospf_r.get('path_str', '')),
            'all_arrived'       : _safe_bool(all(r.get('arrived', False)
                                       for r in [dqn, ospf_s, ospf_r])),
        }

        dqn_d = float(dqn.get('total_delay', 0))
        ospf_s_d = float(ospf_s.get('total_delay', 0))
        ospf_r_d = float(ospf_r.get('total_delay', 0))

        if ospf_s_d > 0:
            comparison['dqn_vs_static_pct'] = round(
                (ospf_s_d - dqn_d) / ospf_s_d * 100, 1
            )
        if ospf_r_d > 0:
            comparison['dqn_vs_reactive_pct'] = round(
                (ospf_r_d - dqn_d) / ospf_r_d * 100, 1
            )

        delays = {
            'DQN': dqn_d if dqn.get('arrived') else float('inf'),
            'OSPF_Static': ospf_s_d if ospf_s.get('arrived') else float('inf'),
            'OSPF_Reactive': ospf_r_d if ospf_r.get('arrived') else float('inf'),
        }
        winner = min(delays, key=delays.get)
        comparison['winner'] = str(winner) if delays[winner] != float('inf') else 'NONE'

        return comparison