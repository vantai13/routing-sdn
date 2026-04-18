# network/simulator.py
"""
NetworkSimulator - FIXED cho low bandwidth (4-8 Mbps).

BUG QUAN TRONG:
  Formula cu: queuing = 1000 / (service_slack * 8)
  Voi BW=6Mbps: MỌI utilization (30%-95%) deu bi cap ve 15ms
  -> Agent KHONG PHAN BIET DUOC giua normal va congested!

FIX: 
  Formula moi: queuing = base_delay * rho / (1 - rho)
  Day la M/M/1 chuan, KHONG PHU THUOC vao bandwidth tuyet doi.
  Range: 4.3ms (rho=0.3) -> 20ms (rho=0.85) -> 27ms (rho=0.90)
  -> Agent hoc duoc ro rang!
"""

import numpy as np
from collections import deque
from network.scenario_config import SCENARIO_BUILDERS, RANDOM_WEIGHTS


class LinkState:
    HISTORY_SIZE = 10

    def __init__(self, base_delay: float, bandwidth: float,
                 max_queue_size: int = 100):
        self.base_delay     = base_delay
        self.bandwidth      = bandwidth
        self.max_queue_size = max_queue_size

        self.traffic_rate       = 0.0
        self.queue_size         = 0
        self.utilization        = 0.0
        self.queuing_delay      = 0.0
        self.total_delay        = base_delay
        self.packet_loss_rate   = 0.0
        self.dropped_this_step  = 0

        self.delay_history = deque(maxlen=self.HISTORY_SIZE)
        self.loss_history  = deque(maxlen=self.HISTORY_SIZE)

    def update(self, traffic_rate: float, noise_std: float = 0.05):
        """
        FIX: Dung formula M/M/1 chuan: q = base * rho / (1 - rho)
        Thay vi: q = 1000 / (slack * 8) -- formula cu bi flat o BW thap.
        """
        # Noise
        pareto_scale = noise_std * self.bandwidth * 0.3
        noise = np.random.pareto(1.5) * pareto_scale * np.random.choice([-1, 1])
        noise = np.clip(noise, -self.bandwidth * 0.3, self.bandwidth * 0.3)
        self.traffic_rate = max(0.0, traffic_rate + noise)

        # Utilization
        self.utilization = self.traffic_rate / self.bandwidth

        # =============================================
        # FIX: M/M/1 queuing delay CHUAN
        # =============================================
        # Formula: E[W] = (rho / (1 - rho)) * service_time
        # service_time ~ base_delay (propagation + serialization)
        # 
        # Tai sao dung base_delay lam service_time?
        #   - base_delay dai dien cho "thoi gian xu ly 1 packet"
        #   - Voi BW=6Mbps, 1500B packet: serialization = 2ms
        #   - base_delay = 3ms ~ 2ms serial + 1ms propagation
        #   - Formula nay cho range hop ly o MOI bandwidth
        #
        # Cap: base_delay * 8 (max ~24ms cho base=3ms)
        #   - Hop ly vi Mininet voi queue 15 packets:
        #     max_queuing = 15 * 1500 * 8 / 6M = 30ms
        #   - Cap 24ms < 30ms -> conservative, tot cho training
        
        MAX_QUEUING_FACTOR = 8.0  # queuing max = base * 8
        
        if self.utilization >= 1.0:
            # Queue bao hoa
            self.queuing_delay = self.base_delay * MAX_QUEUING_FACTOR
        elif self.utilization >= 0.98:
            # Gan bao hoa - clip nhe
            self.queuing_delay = self.base_delay * MAX_QUEUING_FACTOR * 0.9
        elif self.utilization > 0.01:
            # M/M/1 chuan
            raw_q = self.base_delay * self.utilization / (1.0 - self.utilization)
            self.queuing_delay = min(raw_q, self.base_delay * MAX_QUEUING_FACTOR)
        else:
            self.queuing_delay = 0.0

        self.total_delay = self.base_delay + self.queuing_delay

        # Packet loss (giu nguyen - dung utilization threshold)
        LOSS_THRESHOLD = 0.85
        if self.utilization > LOSS_THRESHOLD:
            overflow = (self.utilization - LOSS_THRESHOLD) / (1.2 - LOSS_THRESHOLD)
            self.packet_loss_rate = float(np.clip(overflow, 0.0, 1.0))
        else:
            self.packet_loss_rate = 0.0

        self.delay_history.append(self.total_delay)
        self.loss_history.append(self.packet_loss_rate)

    @property
    def jitter(self) -> float:
        if len(self.delay_history) < 2:
            return 0.0
        return float(np.std(self.delay_history))

    @property
    def delay_trend(self) -> float:
        h = list(self.delay_history)
        if len(h) < 3:
            return 0.0
        x = np.arange(len(h))
        slope = np.polyfit(x, h, 1)[0]
        return float(slope)

    @property
    def congestion_flag(self) -> float:
        if len(self.delay_history) < 5:
            return 0.0
        threshold = self.base_delay * 1.5
        recent = list(self.delay_history)[-5:]
        high_count = sum(1 for d in recent if d > threshold)
        return 1.0 if high_count >= 3 else 0.0

    def to_dict(self) -> dict:
        return {
            'delay'      : self.total_delay,
            'bw'         : self.bandwidth,
            'utilization': self.utilization,
            'loss_rate'  : self.packet_loss_rate,
            'jitter'     : self.jitter,
        }


class NetworkSimulator:
    def __init__(self, topology, config: dict):
        self.topology = topology
        self.cfg      = config
        self.norm_cfg = config['normalization']

        self.link_states: dict[tuple, LinkState] = {}
        for (src, dst), info in topology.link_info.items():
            self.link_states[(src, dst)] = LinkState(
                base_delay     = info['base_delay'],
                bandwidth      = info['base_bw'],
                max_queue_size = config.get('environment', {}).get('max_queue_size', 100)
            )

        self.queue_lengths: dict[str, float] = {
            node: 0.0 for node in topology.nodes
        }

        self._base_traffic_rates: dict[tuple, float] = {}
        self._compute_base_traffic()

        self._failed_links: set = set()
        self._failure_delay: float = 500.0

    def _compute_base_traffic(self):
        for link, state in self.link_states.items():
            self._base_traffic_rates[link] = state.bandwidth * 0.30

    # -- Failure persistence API --

    def inject_link_failure(self, src: str, dst: str,
                            fake_delay: float = 500.0):
        if (src, dst) not in self.link_states:
            return
        self._failed_links.add((src, dst))
        self._failure_delay = fake_delay
        self._apply_failures()

    def remove_link_failure(self, src: str, dst: str):
        self._failed_links.discard((src, dst))
        if (src, dst) in self.link_states:
            self.link_states[(src, dst)].traffic_rate = \
                self._base_traffic_rates.get((src, dst),
                self.link_states[(src, dst)].bandwidth * 0.30)

    def _apply_failures(self):
        for (src, dst) in self._failed_links:
            if (src, dst) not in self.link_states:
                continue
            state = self.link_states[(src, dst)]
            state.total_delay      = self._failure_delay
            state.queuing_delay    = self._failure_delay - state.base_delay
            state.utilization      = 10.0
            state.packet_loss_rate = 1.0
            state.traffic_rate     = state.bandwidth * 10.0
            state.delay_history = deque(
                [self._failure_delay] * state.HISTORY_SIZE,
                maxlen=state.HISTORY_SIZE
            )
            state.loss_history = deque(
                [1.0] * state.HISTORY_SIZE,
                maxlen=state.HISTORY_SIZE
            )
            self.queue_lengths[src] = 0.99

    def reset(self):
        self._failed_links.clear()
        self._compute_base_traffic()
        for link, state in self.link_states.items():
            state.traffic_rate = self._base_traffic_rates[link]
            state.queue_size   = 0
            state.delay_history.clear()
            state.loss_history.clear()
        for node in self.queue_lengths:
            self.queue_lengths[node] = 0.0
        for link, state in self.link_states.items():
            state.update(self._base_traffic_rates[link])

    # -- Getters --

    def get_link_stats(self, src: str, dst: str) -> dict:
        return self.link_states[(src, dst)].to_dict()

    def get_queue_length(self, node: str) -> float:
        return self.queue_lengths[node]

    def get_link_utilization(self, src: str, dst: str) -> float:
        return float(np.clip(self.link_states[(src, dst)].utilization, 0.0, 1.0))

    def get_link_loss_rate(self, src: str, dst: str) -> float:
        return self.link_states[(src, dst)].packet_loss_rate

    def get_link_jitter(self, src: str, dst: str) -> float:
        return self.link_states[(src, dst)].jitter
    
    def get_link_measured_delay(self, src: str, dst: str) -> float:
        """
        Trả về delay 'đo được' của link.
        Trong simulation: đây chính là total_delay (ground truth).
        Trong Mininet: feature này sẽ được feed từ DelayProber.
        """
        if (src, dst) in self.link_states:
            return self.link_states[(src, dst)].total_delay
        return 5.0

    def get_link_delay_trend(self, src: str, dst: str) -> float:
        return self.link_states[(src, dst)].delay_trend

    def get_link_congestion_flag(self, src: str, dst: str) -> float:
        return self.link_states[(src, dst)].congestion_flag

    def get_avg_utilization_history(self, src: str, dst: str,
                                    window: int = 10) -> float:
        state = self.link_states[(src, dst)]
        if len(state.delay_history) < 2:
            return state.utilization
        delays = list(state.delay_history)[-window:]
        avg_delay = np.mean(delays)
        return float(np.clip(avg_delay / (state.base_delay * 3.0), 0.0, 1.0))

    # -- Scenario injection --

    def inject_traffic(self, scenario: str = 'normal'):
        self.reset()

        if scenario == 'random':
            names   = list(RANDOM_WEIGHTS.keys())
            weights = list(RANDOM_WEIGHTS.values())
            scenario = np.random.choice(names, p=weights)

        builder = SCENARIO_BUILDERS.get(scenario)
        if builder is None:
            builder = SCENARIO_BUILDERS['normal']

        new_rates = builder(self.link_states)
        for link, rate in new_rates.items():
            if link in self.link_states:
                self.link_states[link].traffic_rate = rate

        self._update_all_links()
        self._update_node_queues()

    def _update_all_links(self):
        for link, state in self.link_states.items():
            noise_frac = 0.05
            state.update(state.traffic_rate, noise_std=noise_frac)

    def _update_node_queues(self):
        for node in self.topology.nodes:
            incoming_utils = []
            for (src, dst), state in self.link_states.items():
                if dst == node:
                    incoming_utils.append(state.utilization)
            if incoming_utils:
                self.queue_lengths[node] = float(
                    np.clip(max(incoming_utils), 0.0, 1.0)
                )
            else:
                self.queue_lengths[node] = 0.0

    def step_time(self):
        for link, state in self.link_states.items():
            base_rate = self._base_traffic_rates[link]
            new_rate = 0.90 * state.traffic_rate + 0.10 * base_rate
            noise = np.random.normal(0, base_rate * 0.03)
            new_rate = max(0.0, new_rate + noise)
            state.update(new_rate)

        self._update_node_queues()

        if self._failed_links:
            self._apply_failures()

    @property
    def current_stats(self) -> dict:
        return {
            link: state.to_dict()
            for link, state in self.link_states.items()
        }

    @current_stats.setter
    def current_stats(self, value):
        for link, stats in value.items():
            if link in self.link_states:
                state = self.link_states[link]
                if 'delay' in stats and stats['delay'] > state.base_delay * 5:
                    state.traffic_rate = state.bandwidth * 1.5
                    state.update(state.traffic_rate)