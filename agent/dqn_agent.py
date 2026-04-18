# agent/dqn_agent.py
"""
DQN Agent - phiên bản v2 với Softmax Exploration + Entropy Bonus.

THAY ĐỔI CHÍNH SO VỚI V1:
===========================
1. Thêm select_action_softmax() — Boltzmann/Softmax exploration
   Lý do: epsilon-greedy gây policy collapse (agent luôn chọn E2)
   vì khi exploit, nó 100% chọn action tốt nhất mà không bao giờ 
   "thử" các action có Q gần bằng nhau.
   Softmax: P(a) = exp(Q(a)/T) / Σexp(Q(a)/T)
   → action tốt hơn được chọn nhiều hơn, nhưng action khác vẫn có cơ hội
   → agent học phân biệt giữa các action gần nhau → không collapse

2. Thêm entropy_bonus vào loss function
   Lý do: entropy bonus = -Σ P(a) log P(a) thêm vào loss
   → network bị phạt khi policy quá "tự tin" vào một action
   → tự nhiên duy trì đa dạng trong quá trình học

3. Giữ epsilon-greedy cũ để backward compatible
   → select_action() vẫn là epsilon-greedy (dùng khi eval với epsilon=0)
   → select_action_softmax() dùng trong training

CÁCH DÙNG:
    # Trong training loop:
    action = agent.select_action_softmax(state, valid_mask)
    
    # Trong evaluation:
    agent.epsilon = 0.0
    action = agent.select_action(state, valid_mask)  # pure greedy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os

from agent.q_network import QNetwork
from agent.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer


class DQNAgent:
    """
    DQN Agent với Softmax Exploration và Entropy Bonus.

    Các cải tiến so với epsilon-greedy thuần:
    - select_action_softmax(): Boltzmann exploration với temperature schedule
    - train_step(): thêm entropy_bonus vào loss
    - decay_temperature(): giảm temperature theo episode (tương tự epsilon_decay)
    """

    def __init__(self, state_size: int, action_size: int, config: dict):
        self.state_size  = state_size
        self.action_size = action_size

        agent_cfg = config['agent']
        # ── Hyperparameters cũ (giữ để backward compat) ──
        self.gamma              = agent_cfg['gamma']
        self.epsilon            = agent_cfg['epsilon_start']
        self.epsilon_end        = agent_cfg['epsilon_end']
        self.epsilon_decay      = agent_cfg['epsilon_decay']
        self.lr                 = agent_cfg['learning_rate']
        self.batch_size         = agent_cfg['batch_size']
        self.target_update_freq = agent_cfg['target_update_freq']
        hidden_layers           = agent_cfg['hidden_layers']

        # ── Softmax/Boltzmann parameters (MỚI) ──
        # Temperature T: cao → exploration nhiều (gần uniform)
        #                thấp → exploitation nhiều (gần greedy)
        # Bắt đầu với T=2.0, decay về T_min=0.1 trong suốt training
        #
        # Tại sao T_start=2.0?
        # Với Q-values điển hình trong [-2, 10], T=2.0 cho phân phối
        # gần đủ uniform để khám phá. T=0.1 thì gần như greedy nhưng
        # vẫn có xác suất nhỏ cho action thứ 2, thứ 3.
        self.temperature        = agent_cfg.get('temp_start', 2.0)
        self.temperature_end    = agent_cfg.get('temp_end', 0.1)
        self.temperature_decay  = agent_cfg.get('temp_decay', 0.9985)

        # ── Entropy bonus coefficient (MỚI) ──
        # Entropy bonus = entropy_coef * H(π) được cộng vào loss
        # H(π) = -Σ P(a) log P(a) — cao khi policy đa dạng
        # entropy_coef: bắt đầu cao (0.05), giảm dần về 0.001
        # Tại sao giảm dần? Vì cuối training cần exploit nhiều hơn
        self.entropy_coef       = agent_cfg.get('entropy_coef', 0.05)
        self.entropy_coef_end   = agent_cfg.get('entropy_coef_end', 0.001)
        self.entropy_coef_decay = agent_cfg.get('entropy_coef_decay', 0.9990)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[Agent] Device: {self.device}")

        # Networks
        self.main_net   = QNetwork(state_size, action_size, hidden_layers).to(self.device)
        self.target_net = QNetwork(state_size, action_size, hidden_layers).to(self.device)
        self.target_net.load_state_dict(self.main_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.main_net.parameters(), lr=self.lr)

        # Buffer
        use_per = agent_cfg.get('use_per', True)
        if use_per:
            self.buffer = PrioritizedReplayBuffer(
                capacity          = agent_cfg['buffer_capacity'],
                alpha             = agent_cfg.get('per_alpha', 0.6),
                beta_start        = agent_cfg.get('per_beta_start', 0.4),
                beta_end          = agent_cfg.get('per_beta_end', 1.0),
                beta_anneal_steps = agent_cfg.get('per_beta_steps', 100000),
            )
            self.use_per = True
        else:
            self.buffer = ReplayBuffer(capacity=agent_cfg['buffer_capacity'])
            self.use_per = False

        self.total_steps  = 0
        self.loss_history = []

        print(f"[Agent] Softmax T={self.temperature:.2f}→{self.temperature_end:.2f}, "
              f"entropy_coef={self.entropy_coef:.3f}→{self.entropy_coef_end:.3f}")

    # ══════════════════════════════════════════════════════════════
    # METHOD 1a: select_action — Epsilon-greedy (giữ cho backward compat + eval)
    # ══════════════════════════════════════════════════════════════
    def select_action(self, state: np.ndarray,
                      valid_mask: np.ndarray = None) -> int:
        """
        Epsilon-greedy — GIỮ NGUYÊN để eval (epsilon=0) và backward compat.
        KHÔNG dùng trong training nếu muốn tránh policy collapse.
        """
        if valid_mask is None:
            valid_mask = np.ones(self.action_size, dtype=bool)

        if np.random.random() < self.epsilon:
            valid_actions = np.where(valid_mask)[0]
            return int(np.random.choice(valid_actions))

        q_values = self.main_net.get_action_values(state, self.device)
        q_values_np = q_values.cpu().numpy()
        q_values_np[~valid_mask] = -np.inf
        return int(np.argmax(q_values_np))

    # ══════════════════════════════════════════════════════════════
    # METHOD 1b: select_action_softmax — Softmax/Boltzmann (MỚI, dùng trong training)
    # ══════════════════════════════════════════════════════════════
    def select_action_softmax(self, state: np.ndarray,
                               valid_mask: np.ndarray = None) -> int:
        """
        Softmax/Boltzmann exploration — DÙNG TRONG TRAINING thay cho epsilon-greedy.

        Công thức: P(a) = exp(Q(a) / T) / Σ_valid exp(Q(a') / T)

        Tại sao tốt hơn epsilon-greedy:
        - Epsilon-greedy: 80% chọn greedy, 20% random hoàn toàn
          → agent không phân biệt được "action tệ thứ 2" vs "action tệ hoàn toàn"
          → khi exploit, agent lock vào một action dù action kế tiếp cũng gần tốt bằng
        - Softmax: nếu Q(E2)=5.0, Q(E3)=4.8, Q(E1)=2.0 với T=1.0:
          P(E2)=45%, P(E3)=40%, P(E1)=15%
          → agent học "E2 tốt hơn E3 một chút, E1 tệ hơn nhiều"
          → không collapse vào E2 mãi, vẫn thử E3 thường xuyên

        Args:
            state     : numpy array state hiện tại
            valid_mask: bool array, True = action hợp lệ

        Returns:
            action (int)
        """
        if valid_mask is None:
            valid_mask = np.ones(self.action_size, dtype=bool)

        # Lấy Q-values từ main network
        q_values = self.main_net.get_action_values(state, self.device)
        q_values_np = q_values.cpu().numpy().astype(np.float64)

        # Mask action không hợp lệ (gán -inf để không bao giờ được chọn)
        q_masked = q_values_np.copy()
        q_masked[~valid_mask] = -np.inf

        # Lọc chỉ lấy valid actions để tính softmax
        valid_indices = np.where(valid_mask)[0]
        valid_q       = q_masked[valid_indices]

        # Numerical stability: trừ max trước khi exp
        # Tại sao? exp(Q/T) với Q lớn → overflow. Trừ max không đổi phân phối.
        valid_q_shifted = valid_q - np.max(valid_q)

        # Tính softmax với temperature
        exp_q = np.exp(valid_q_shifted / max(self.temperature, 1e-6))
        probs = exp_q / (np.sum(exp_q) + 1e-10)

        # Sample theo phân phối
        chosen_local_idx = np.random.choice(len(valid_indices), p=probs)
        return int(valid_indices[chosen_local_idx])

    # ══════════════════════════════════════════════════════════════
    # METHOD 2: remember
    # ══════════════════════════════════════════════════════════════
    def remember(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    # ══════════════════════════════════════════════════════════════
    # METHOD 3: train_step — với Entropy Bonus (MỚI)
    # ══════════════════════════════════════════════════════════════
    def train_step(self) -> float:
        """
        Train step với entropy bonus thêm vào loss.

        Loss = TD_loss + entropy_coef * H(π)
        
        H(π) = -Σ P(a|s) log P(a|s) = entropy của policy tại mỗi state trong batch
        
        Tại sao entropy bonus giúp?
        Khi entropy_bonus cao, network bị phạt nếu softmax của Q-values
        quá peaked (một action dominate hoàn toàn). Điều này "kéo" Q-values
        của các actions về gần nhau hơn → agent phân biệt qua reward
        thực sự, không phải overfitting vào một action.
        
        Lưu ý: entropy tính trên Q-values của states trong batch (không phải
        trajectory), nên nó không bias về một state cụ thể.
        """
        if not self.buffer.is_ready(self.batch_size):
            return None

        # Sample từ buffer
        if self.use_per:
            states, actions, rewards, next_states, dones, is_weights, indices = \
                self.buffer.sample(self.batch_size)
            is_weights_t = torch.FloatTensor(is_weights).to(self.device)
        else:
            states, actions, rewards, next_states, dones = \
                self.buffer.sample(self.batch_size)
            is_weights_t = torch.ones(self.batch_size).to(self.device)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # Q prediction và TD target (Double DQN — giữ nguyên)
        all_q  = self.main_net(states_t)
        q_pred = all_q.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            best_actions = self.main_net(next_states_t).argmax(dim=1)
            q_next_max   = self.target_net(next_states_t).gather(
                1, best_actions.unsqueeze(1)
            ).squeeze(1)
            q_target = rewards_t + self.gamma * q_next_max * (1.0 - dones_t)

        # TD error để update PER priorities
        td_errors = (q_pred - q_target).detach().cpu().numpy()

        # Huber loss với IS weights
        elementwise_loss = F.smooth_l1_loss(q_pred, q_target, reduction='none')
        td_loss = (elementwise_loss * is_weights_t).mean()

        # ── Entropy Bonus (MỚI) ──────────────────────────────────
        # Tính entropy của policy softmax từ Q-values của batch
        # all_q shape: (batch_size, action_size)
        # softmax_probs shape: (batch_size, action_size)
        #
        # Temperature trong entropy bonus: dùng temperature hiện tại
        # để tính softmax (nhất quán với select_action_softmax)
        T = max(self.temperature, 0.01)
        softmax_probs = F.softmax(all_q / T, dim=1)  # (batch, actions)
        log_probs     = F.log_softmax(all_q / T, dim=1)
        entropy       = -(softmax_probs * log_probs).sum(dim=1).mean()  # scalar
        # entropy_bonus âm khi entropy cao → trừ vào loss = khuyến khích entropy cao
        entropy_bonus = -self.entropy_coef * entropy

        # Total loss
        loss = td_loss + entropy_bonus

        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.main_net.parameters(), max_norm=10)
        self.optimizer.step()

        # Update PER priorities
        if self.use_per:
            self.buffer.update_priorities(indices, td_errors)

        # Update target network
        self.total_steps += 1
        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.main_net.state_dict())

        loss_val = loss.item()
        self.loss_history.append(loss_val)
        return loss_val

    # ══════════════════════════════════════════════════════════════
    # METHOD 4a: decay_epsilon — giữ nguyên
    # ══════════════════════════════════════════════════════════════
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end,
                           self.epsilon * self.epsilon_decay)

    # ══════════════════════════════════════════════════════════════
    # METHOD 4b: decay_temperature — MỚI
    # ══════════════════════════════════════════════════════════════
    def decay_temperature(self):
        """
        Giảm temperature sau mỗi episode.

        Tại sao gọi sau episode (không sau mỗi step)?
        Giống lý do decay_epsilon: để tốc độ decay nhất quán theo số episode,
        không phụ thuộc vào độ dài episode.

        Lịch trình: T = max(T_min, T * T_decay)
        """
        self.temperature = max(self.temperature_end,
                               self.temperature * self.temperature_decay)
        # Cũng decay entropy_coef theo thời gian
        self.entropy_coef = max(self.entropy_coef_end,
                                self.entropy_coef * self.entropy_coef_decay)

    # ══════════════════════════════════════════════════════════════
    # METHOD 5: Save/Load — thêm save temperature và entropy_coef
    # ══════════════════════════════════════════════════════════════
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'main_net_state'  : self.main_net.state_dict(),
            'target_net_state': self.target_net.state_dict(),
            'optimizer_state' : self.optimizer.state_dict(),
            'epsilon'         : self.epsilon,
            'temperature'     : self.temperature,
            'entropy_coef'    : self.entropy_coef,
            'total_steps'     : self.total_steps,
        }, filepath)
        print(f"[Agent] Saved → {filepath} "
              f"(ε={self.epsilon:.3f}, T={self.temperature:.3f})")

    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.main_net.load_state_dict(checkpoint['main_net_state'])
        self.target_net.load_state_dict(checkpoint['target_net_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.epsilon     = checkpoint['epsilon']
        self.total_steps = checkpoint['total_steps']
        # Load temperature nếu có (backward compat với model cũ không có)
        self.temperature  = checkpoint.get('temperature',  self.temperature_end)
        self.entropy_coef = checkpoint.get('entropy_coef', self.entropy_coef_end)
        print(f"[Agent] Loaded ← {filepath}  "
              f"(ε={self.epsilon:.3f}, T={self.temperature:.3f})")