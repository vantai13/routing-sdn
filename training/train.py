# training/train_v2.py
"""
Training script v2 — fix policy collapse bằng Softmax Exploration.

THAY ĐỔI CHÍNH SO VỚI V1:
===========================
1. run_training_loop() dùng select_action_softmax() thay epsilon-greedy
2. Thêm decay_temperature() sau mỗi episode
3. Diversity check chi tiết hơn: in Q-gap giữa actions, không chỉ first-hop
4. Consolidation phase: dùng temperature thấp thay vì epsilon cố định

CÁCH CHẠY:
    python training/train_v2.py --strategy curriculum
    python training/train_v2.py --strategy single --scenario bottleneck_E
"""

import yaml
import numpy as np
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from datetime import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sdn_env import SDNRoutingEnv
from agent.dqn_agent import DQNAgent
from utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


def load_config(path: str = 'config/default.yaml') -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def _setup_logger(tag: str):
    os.makedirs('logs/training', exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    setup_logger(f'logs/training/train_{tag}_{ts}.log')


def _plot_training(rewards, successes, losses, label):
    os.makedirs('results', exist_ok=True)

    def moving_avg(data, w=50):
        if len(data) < w:
            return data
        return np.convolve(data, np.ones(w) / w, mode='valid')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f'Training: {label}', fontsize=12)

    ax = axes[0]
    ax.plot(rewards, alpha=0.3, color='steelblue')
    ax.plot(moving_avg(rewards), color='steelblue', linewidth=2)
    ax.set_title('Reward theo episode')
    ax.set_xlabel('Episode')
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    if len(successes) >= 100:
        ax.plot(moving_avg(successes, 100), color='seagreen', linewidth=2)
    ax.set_title('Success rate (avg 100)')
    ax.set_ylim([0, 1.05])
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    if losses:
        ax.plot(losses, alpha=0.3, color='coral')
        ax.plot(moving_avg(losses), color='coral', linewidth=2)
    ax.set_title('Loss')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = f'results/training_{label}.png'
    plt.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"[Train] Biểu đồ lưu tại: {save_path}")


def _check_diversity_and_q_gap(env, agent, n_samples=50):
    """
    Kiểm tra diversity của policy và Q-gap giữa các actions tại SRC.

    Trả về:
    - first_hop_counts: dict {hop_name: count}
    - top_pct: % episode chọn first-hop phổ biến nhất
    - q_gaps: dict {action: Q_value} tại SRC (trung bình)
    - diversity_ok: True nếu không collapse

    Tại sao check Q-gap?
    Nếu Q(E2) >> Q(E1) và Q(E2) >> Q(E3) → agent collapse về E2
    Nếu Q-values xấp xỉ nhau → agent vẫn đang học phân biệt
    """
    old_T = agent.temperature
    agent.temperature = 0.01  # gần greedy để đo deterministic policy

    path_counts = Counter()
    q_at_src = []

    for i in range(n_samples):
        np.random.seed(i)
        state, _ = env.reset()
        path = [env.current_node]
        done = False
        steps = 0

        # Thu thập Q-values tại SRC
        import torch
        with torch.no_grad():
            q_vals = agent.main_net.get_action_values(state, agent.device).cpu().numpy()
        q_at_src.append(q_vals)

        while not done and steps < 15:
            mask = env.get_valid_action_mask()
            action = agent.select_action(state, mask)  # greedy với T=0.01
            state, _, term, trunc, info = env.step(action)
            done = term or trunc
            path.append(info['curr_node'])
            steps += 1

        first_hop = path[1] if len(path) > 1 else '?'
        path_counts[first_hop] += 1

    agent.temperature = old_T  # khôi phục

    # Tính Q-values trung bình tại SRC
    q_mean = np.mean(q_at_src, axis=0)
    topo = env.topology
    src_neighbors = topo.get_neighbors(topo.source)
    q_gap_info = {nb: float(q_mean[topo.node_to_idx[nb]])
                  for nb in src_neighbors if nb in topo.node_to_idx}

    top_pct = path_counts.most_common(1)[0][1] / n_samples * 100
    diversity_ok = top_pct < 70 and len(path_counts) >= 2

    return path_counts, top_pct, q_gap_info, diversity_ok


# ══════════════════════════════════════════════════════════════
# Core training loop — PHIÊN BẢN V2 với Softmax
# ══════════════════════════════════════════════════════════════

def run_training_loop(env, agent, n_episodes,
                      log_every=100, save_path=None, save_every=500,
                      scenario_label='', total_episodes=None,
                      use_softmax=True):
    """
    Training loop v2.

    THAY ĐỔI SO VỚI V1:
    - Nếu use_softmax=True: dùng select_action_softmax() thay epsilon-greedy
    - Sau mỗi episode: gọi decay_temperature() thay vì chỉ decay_epsilon()
    - Diversity check chi tiết hơn mỗi 1000 episodes

    Args:
        use_softmax: True → dùng softmax exploration, False → epsilon-greedy cũ
    """
    if total_episodes is None:
        total_episodes = n_episodes

    reward_history  = []
    success_history = []
    loss_history    = []

    for episode in range(1, n_episodes + 1):
        ep_progress = (episode - 1) / total_episodes
        env.set_episode_progress(ep_progress)

        state, _ = env.reset()
        ep_reward = 0.0
        ep_losses = []
        arrived   = False
        done      = False

        while not done:
            valid_mask = env.get_valid_action_mask()

            # ── THAY ĐỔI CHÍNH: dùng softmax thay epsilon-greedy ──
            if use_softmax:
                action = agent.select_action_softmax(state, valid_mask)
            else:
                action = agent.select_action(state, valid_mask)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)

            state      = next_state
            ep_reward += reward
            if info.get('arrived'):
                arrived = True

        # Decay exploration sau mỗi episode
        agent.decay_epsilon()
        if use_softmax:
            agent.decay_temperature()  # MỚI: decay temperature

        reward_history.append(ep_reward)
        success_history.append(1 if arrived else 0)
        if ep_losses:
            loss_history.append(np.mean(ep_losses))

        if episode % log_every == 0:
            avg_reward  = np.mean(reward_history[-log_every:])
            avg_success = np.mean(success_history[-log_every:]) * 100
            avg_loss    = np.mean(loss_history[-log_every:]) if loss_history else 0
            T_str = f" | T={agent.temperature:.3f}" if use_softmax else ""
            logger.info(
                f"[{scenario_label}] Ep {episode:5d}/{n_episodes} | "
                f"Reward: {avg_reward:8.2f} | "
                f"Success: {avg_success:5.1f}% | "
                f"Loss: {avg_loss:.4f} | "
                f"ε={agent.epsilon:.3f}{T_str} | "
                f"H_coef={agent.entropy_coef:.4f} | "
                f"Buffer: {len(agent.buffer):6d}"
            )

        # Diversity check mỗi 1000 episodes — chi tiết hơn v1
        if episode % 1000 == 0:
            path_counts, top_pct, q_gaps, diversity_ok = \
                _check_diversity_and_q_gap(env, agent, n_samples=50)

            logger.info(
                f"  [Diversity ep{episode}] "
                f"first-hop: {dict(sorted(path_counts.items()))} "
                f"| top={top_pct:.0f}% | unique={len(path_counts)}"
            )

            # In Q-gap để debug collapse
            q_str = ", ".join(f"{k}={v:.2f}" for k, v in sorted(q_gaps.items()))
            logger.info(f"  [Q-values@SRC] {q_str} | T={agent.temperature:.3f}")

            if diversity_ok:
                logger.info(f"  ✅ Good diversity — agent đang học phân biệt actions")
            else:
                logger.info(f"  ⚠️  COLLAPSE RISK — top first-hop = {top_pct:.0f}%")
                # Tính Q-spread để hiểu mức độ collapse
                if q_gaps:
                    q_vals = list(q_gaps.values())
                    q_spread = max(q_vals) - min(q_vals)
                    logger.info(f"  [Q-spread] max-min = {q_spread:.3f}")
                    if q_spread < 0.5:
                        logger.info(f"  → Q-values gần nhau ({q_spread:.3f}) — "
                                    f"collapse do exploration suy yếu, không phải Q học sai")
                    else:
                        logger.info(f"  → Q-values cách nhau ({q_spread:.3f}) — "
                                    f"agent thực sự prefer một action, cần tăng entropy_coef")

        if save_path and episode % save_every == 0:
            agent.save(save_path.replace('.pth', f'_ep{episode}.pth'))

    return agent, reward_history, success_history, loss_history


# ══════════════════════════════════════════════════════════════
# Curriculum v2 — dùng softmax + bỏ consolidation problematic
# ══════════════════════════════════════════════════════════════

def _get_scenario_for_episode(episode: int, total: int) -> str:
    import numpy as np
    
    p = episode / total
    if p < 0.30:
        # Phase 1: Foundation — chỉ normal, học đến đích
        return 'normal'
    elif p < 0.50:
        # Phase 2: Awareness — bắt đầu thấy congestion
        return np.random.choice(
            ['normal', 'bottleneck_E'],
            p=[0.50, 0.50])
    elif p < 0.70:
        # Phase 3: Adaptation — multi-path congestion + cross-link congestion
        # FIX 2: Thêm congestion_crosslink để agent học tránh path dài qua cross-links
        return np.random.choice(
            ['normal', 'bottleneck_E', 'congestion_top', 
             'congestion_crosslink', 'bursty_traffic'],
            p=[0.20, 0.25, 0.25, 0.20, 0.10])
    elif p < 0.85:
        # Phase 4: Resilience — thêm netem + cross-link scenarios
        return np.random.choice(
            ['normal', 'bottleneck_E', 'congestion_top',
             'congestion_crosslink',
             'link_failure_EC',
             'netem_bottleneck_E', 'netem_link_failure_EC',
             'bursty_traffic'],
            p=[0.10, 0.14, 0.14, 0.12, 0.16, 0.12, 0.12, 0.10])
    else:
        # Phase 5: Mastery — tất cả scenarios
        return np.random.choice(
            ['normal', 'bottleneck_E', 'congestion_top',
             'congestion_crosslink',
             'link_failure_EC', 'high_load', 'multi_failure',
             'netem_bottleneck_E', 'netem_congestion_top',
             'netem_link_failure_EC', 'bursty_traffic'],
            p=[0.06, 0.10, 0.10, 0.10,
               0.11, 0.06, 0.05,
               0.12, 0.10, 0.10, 0.10])

def _get_phase_name(episode: int, total: int) -> str:
    p = episode / total
    if p < 0.30: return "Phase1:Foundation"
    if p < 0.50: return "Phase2:Awareness"
    if p < 0.70: return "Phase3:Adaptation"
    if p < 0.85: return "Phase4:Resilience"
    return "Phase5:Mastery"


def train_curriculum_v2(config_path: str = 'config/default.yaml'):
    """
    Curriculum Learning v2 — với Softmax Exploration.

    KHÁC BIỆT SO VỚI V1:
    1. Training loop dùng select_action_softmax() thay epsilon-greedy
    2. Sau mỗi episode: decay_temperature() thay vì chỉ decay_epsilon()
    3. KHÔNG có consolidation phase (vì nó làm đông cứng policy xấu)
       Thay vào đó: Phase5 kéo dài hơn với temperature thấp dần = tự nhiên exploit
    4. Phase transitions: không reset epsilon mà reset temperature
       (temperature tự nhiên hơn vì không "đột ngột" random 55%)
    5. Diversity check chi tiết hơn với Q-gap analysis

    Tại sao bỏ consolidation phase?
    Consolidation với ε=0.05 cố định làm 2 điều xấu:
    - Nếu policy đang tốt (diverse): epsilon lock vào exploit, đủ để maintain
    - Nếu policy đang xấu (collapsed): không có đủ exploration để fix
    Với softmax temperature thấp (T=0.2-0.5), agent tự nhiên exploit nhiều
    mà không cần phase riêng — và vẫn có exploration nhỏ cho diversity.
    """
    cfg = load_config(config_path)
    _setup_logger('curriculum_v2')

    n_episodes = cfg['training']['n_episodes']
    save_every = cfg['training']['save_every']
    log_every  = cfg['training']['log_every']

    env   = SDNRoutingEnv(cfg, scenario='normal')
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg)

    logger.info(f"\n{'='*60}")
    logger.info(f"  Training v2 — Softmax Exploration + Entropy Bonus")
    logger.info(f"  Config  : {config_path}")
    logger.info(f"  Episodes: {n_episodes}")
    logger.info(f"  State   : {env.state_size}D | Actions: {env.n_nodes}")
    logger.info(f"  T_start={agent.temperature:.2f} → T_end={agent.temperature_end:.2f}")
    logger.info(f"  H_coef ={agent.entropy_coef:.3f} → H_end={agent.entropy_coef_end:.4f}")
    logger.info(f"{'='*60}\n")
    logger.info("  Phase schedule (giống v1 nhưng không có consolidation):")
    logger.info("  0%-30%  : Foundation (normal only)")
    logger.info("  30%-50% : Awareness  (+ bottleneck_E)")
    logger.info("  50%-70% : Adaptation (+ congestion_top)")
    logger.info("  70%-85% : Resilience (+ link_failure_EC)")
    logger.info("  85%-100%: Mastery    (all scenarios)\n")
    start_time = datetime.now()

    reward_history  = []
    success_history = []
    loss_history    = []
    prev_phase      = ""

    # Phase transitions: thay vì reset epsilon, chỉ log transition
    # Temperature tự nhiên giảm qua decay → không cần reset đột ngột
    PHASE_NOTES = {
        "Phase1:Foundation" : "Train normal — agent học đến đích cơ bản",
        "Phase2:Awareness"  : "+ bottleneck — agent bắt đầu thấy congestion",
        "Phase3:Adaptation" : "+ congestion_top — multi-path congestion",
        "Phase4:Resilience" : "+ link_failure — agent học fail recovery",
        "Phase5:Mastery"    : "All scenarios — agent tổng quát hóa",
    }

    for episode in range(1, n_episodes + 1):
        scenario         = _get_scenario_for_episode(episode - 1, n_episodes)
        phase            = _get_phase_name(episode - 1, n_episodes)
        episode_progress = (episode - 1) / n_episodes

        if phase != prev_phase:
            logger.info(f"\n  ▶ {phase}: {PHASE_NOTES[phase]}")
            logger.info(f"    T={agent.temperature:.3f}, H_coef={agent.entropy_coef:.4f}")
        prev_phase = phase

        env.scenario = scenario
        env.set_episode_progress(episode_progress)

        state, _ = env.reset()
        ep_reward = 0.0
        ep_losses = []
        arrived   = False
        done      = False

        while not done:
            valid_mask = env.get_valid_action_mask()
            # ── CORE CHANGE: Softmax thay epsilon-greedy ──
            action = agent.select_action_softmax(state, valid_mask)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)

            state      = next_state
            ep_reward += reward
            if info.get('arrived'):
                arrived = True

        # Decay cả epsilon lẫn temperature
        agent.decay_epsilon()
        agent.decay_temperature()

        reward_history.append(ep_reward)
        success_history.append(1 if arrived else 0)
        if ep_losses:
            loss_history.append(np.mean(ep_losses))

        if episode % log_every == 0:
            avg_reward  = np.mean(reward_history[-log_every:])
            avg_success = np.mean(success_history[-log_every:]) * 100
            avg_loss    = np.mean(loss_history[-log_every:]) if loss_history else 0
            logger.info(
                f"Ep {episode:5d}/{n_episodes} | {phase:<22} | "
                f"Reward: {avg_reward:7.2f} | Success: {avg_success:5.1f}% | "
                f"Loss: {avg_loss:.4f} | T={agent.temperature:.3f} | "
                f"ε={agent.epsilon:.3f} | H={agent.entropy_coef:.4f} | "
                f"Buffer: {len(agent.buffer):6d}"
            )

        # Diversity + Q-gap check mỗi 1000 episodes
        if episode % 1000 == 0:
            path_counts, top_pct, q_gaps, diversity_ok = \
                _check_diversity_and_q_gap(env, agent, n_samples=50)

            logger.info(
                f"  [Diversity ep{episode}] "
                f"first-hop: {dict(sorted(path_counts.items()))} "
                f"| top={top_pct:.0f}% | unique={len(path_counts)}"
            )
            q_str = " | ".join(f"{k}={v:.2f}" for k, v in sorted(q_gaps.items()))
            logger.info(f"  [Q@SRC] {q_str}")

            if diversity_ok:
                logger.info(f"  ✅ Good diversity")
            else:
                logger.info(f"  ⚠️  Collapse risk — top={top_pct:.0f}%")
                # Với softmax: tăng entropy_coef tạm thời thay vì boost epsilon
                if top_pct > 90 and agent.entropy_coef < 0.02:
                    old_h = agent.entropy_coef
                    agent.entropy_coef = min(0.05, agent.entropy_coef * 3)
                    logger.info(
                        f"  → Entropy boost: {old_h:.4f} → {agent.entropy_coef:.4f}"
                    )

    # Lưu models
    os.makedirs('saved_models', exist_ok=True)
    agent.save('saved_models/curriculum_v2_final.pth')
    for sc in ['normal', 'bottleneck_E', 'congestion_top',
               'link_failure_EC', 'high_load']:
        agent.save(f'saved_models/{sc}_final.pth')

    end_time = datetime.now()
    logger.info(f"\n✅ Training v2 hoàn thành!")
    logger.info(f"⏱ Thời gian: {end_time - start_time}")
    logger.info(f"  T cuối: {agent.temperature:.4f} (mục tiêu: {agent.temperature_end})")
    logger.info(f"  H_coef: {agent.entropy_coef:.5f}")

    _plot_training(reward_history, success_history, loss_history, 'curriculum_v2')
    return agent


def train_single_v2(scenario='normal', config_path='config/default.yaml'):
    """Single scenario training với softmax."""
    cfg = load_config(config_path)
    _setup_logger(f'{scenario}_v2')

    env   = SDNRoutingEnv(cfg, scenario=scenario)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg)

    n_ep = cfg['training']['n_episodes']
    logger.info(f"\n[Train v2] Single: {scenario} | {n_ep} episodes | Softmax")
    start_time = datetime.now()

    agent, rewards, successes, losses = run_training_loop(
        env, agent,
        n_episodes     = n_ep,
        log_every      = cfg['training']['log_every'],
        save_path      = f'saved_models/{scenario}_final.pth',
        save_every     = cfg['training']['save_every'],
        scenario_label = scenario,
        total_episodes = n_ep,
        use_softmax    = True,
    )

    os.makedirs('saved_models', exist_ok=True)
    agent.save(f'saved_models/{scenario}_final.pth')

    logger.info(f"⏱ Thời gian: {datetime.now() - start_time}")
    _plot_training(rewards, successes, losses, f'{scenario}_v2')
    return agent


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--strategy', type=str, default='curriculum',
                        choices=['single', 'curriculum'])
    parser.add_argument('--scenario', type=str, default='normal')
    parser.add_argument('--config',   type=str, default='config/default.yaml')
    args = parser.parse_args()

    print("="*60)
    print("  DQN ROUTING v2 — Softmax Exploration + Entropy Bonus")
    print(f"  Strategy: {args.strategy}")
    print("="*60)

    if args.strategy == 'single':
        train_single_v2(scenario=args.scenario, config_path=args.config)
    elif args.strategy == 'curriculum':
        train_curriculum_v2(config_path=args.config)