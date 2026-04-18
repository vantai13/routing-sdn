# 🧠 DQN-SDN Routing — Deep Reinforcement Learning for Adaptive Network Routing

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Vue.js](https://img.shields.io/badge/Vue.js-3.x-4FC08D?style=for-the-badge&logo=vue.js&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=for-the-badge&logo=flask&logoColor=white)
![Mininet](https://img.shields.io/badge/Mininet-2.3+-FF6B35?style=for-the-badge)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.2+-0095D5?style=for-the-badge)

**Ứng dụng Deep Q-Network (DQN) vào bài toán định tuyến thích nghi trong mạng SDN**  
_Đánh giá trên cả môi trường mô phỏng (Gymnasium) và thực nghiệm Mininet/Ryu_

</div>

---

## 📋 Mục lục

- [Tổng quan dự án](#-tổng-quan-dự-án)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)
- [Yêu cầu hệ thống](#-yêu-cầu-hệ-thống)
- [Cài đặt](#-cài-đặt)
- [Sử dụng](#-sử-dụng)
- [Thuật toán DQN](#-thuật-toán-dqn)
- [Môi trường & Scenarios](#-môi-trường--scenarios)
- [Kết quả thực nghiệm](#-kết-quả-thực-nghiệm)
- [Giao diện Web](#-giao-diện-web)
- [API Reference](#-api-reference)

---

## 🎯 Tổng quan dự án

Đồ án nghiên cứu ứng dụng **Deep Q-Network (DQN)** — một thuật toán học tăng cường sâu — vào bài toán **định tuyến thích nghi** trong mạng **Software-Defined Networking (SDN)**. Hệ thống được huấn luyện trên môi trường mô phỏng Gymnasium và xác thực trên Mininet với bộ điều khiển Ryu OpenFlow 1.3.

### Đặc điểm nổi bật

| Tính năng | Mô tả |
|---|---|
| **Dueling DQN** | Tách Value function và Advantage function, tăng độ ổn định học |
| **Double DQN** | Giảm overestimation của Q-value bằng cách dùng 2 network riêng biệt |
| **Prioritized Experience Replay** | Ưu tiên học từ các transition có TD error cao |
| **Softmax Exploration** | Boltzmann exploration thay epsilon-greedy, ngăn policy collapse |
| **Entropy Bonus** | Thêm vào loss function để duy trì đa dạng policy trong suốt quá trình học |
| **Curriculum Learning** | Tăng độ khó dần qua 5 phases, từ bình thường đến môi trường phức tạp |
| **Mininet Validation** | Đánh giá thực nghiệm với Ryu controller, iperf3, tc netem |
| **Digital Twin Dashboard** | Giao diện web Vue.js real-time hiển thị trạng thái mạng và quyết định routing |

### Kết quả nổi bật (Mininet — 30 episodes/scenario)

| Scenario | DQN Delay | OSPF Delay | Cải thiện | DQN Packet Loss | OSPF Packet Loss |
|---|---|---|---|---|---|
| Edge Bottleneck | 11.04 ms | 16.93 ms | **+34.8%** ✅ | 0.0% | 3.0% |
| Multi-path Congestion | 11.02 ms | 15.27 ms | **+27.8%** ✅ | 0.0% | 1.0% |
| Edge-Core Link Failure | 11.56 ms | 29.75 ms | **+61.1%** ✅ | 0.7% | 14.7% |
| High Load | 11.99 ms | 18.03 ms | **+33.5%** ✅ | 0.0% | 0.0% |

DQN cũng vượt trội về **throughput**: +165.7% (Bottleneck), +1287.4% (Link Failure) so với OSPF.

---

## 🏗 Kiến trúc hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (Vue.js + Vite)                  │
│  ┌──────────────┐ ┌─────────────┐ ┌────────────────────┐    │
│  │ Live Monitor │ │ DQN Routing │ │ Analytics Dashboard│    │
│  │ TopologyView │ │   DQNView   │ │    GrafanaPanel    │    │
│  └──────────────┘ └─────────────┘ └────────────────────┘    │
└──────────────────────────┬──────────────────────────────────┘
                           │ WebSocket / REST API
┌──────────────────────────▼──────────────────────────────────┐
│            Backend Flask (Port 5000 / 5001)                  │
│  ┌───────────────────┐    ┌────────────────────────────┐     │
│  │   app.py          │    │   api_server.py (DQN)      │     │
│  │ Network Status    │    │ /api/dqn/compare           │     │
│  │ Device Control    │    │ /api/dqn/live_episode      │     │
│  │ Link Management   │    │ /api/dqn/topology          │     │
│  └───────────────────┘    └────────────────────────────┘     │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│               Core DQN Engine (Python)                       │
│  ┌──────────┐ ┌─────────────┐ ┌───────────┐ ┌──────────┐   │
│  │ DQNAgent │ │  QNetwork   │ │  SDNEnv   │ │Simulator │   │
│  │  train   │ │ Dueling Arch│ │ Gymnasium │ │ Network  │   │
│  │  select  │ │  Double DQN │ │  Reward   │ │ Topology │   │
│  └──────────┘ └─────────────┘ └───────────┘ └──────────┘   │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │           Mininet Validation Layer                   │   │
│  │  AgentRunner │ RyuController │ DelayProber           │   │
│  │  ScenarioInjector │ CongestionManager │ FlowManager  │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Kiến trúc Dueling DQN

```
Input State (81D)
       │
   [LayerNorm] → [Trunk: 256 → 128 → 64 (mỗi layer có LayerNorm + ReLU)]
       │
   ┌───┴───┐
   │       │
[Value   [Advantage
 Head]     Head]
(64→32→1) (64→32→n_actions)
   │       │
   └───┬───┘
       │
  Q(s,a) = V(s) + A(s,a) - mean(A)
```

---

## 📁 Cấu trúc thư mục

```
dqn-sdn-routing/
│
├── agent/                      # DQN Agent
│   ├── dqn_agent.py            # Agent v2: Softmax + Entropy Bonus
│   ├── q_network.py            # Dueling DQN với LayerNorm
│   └── replay_buffer.py        # Uniform & Prioritized Experience Replay
│
├── env/                        # Môi trường Gymnasium
│   ├── sdn_env.py              # SDNRoutingEnv — state 81D (5 nhóm A-E)
│   ├── failure_env.py          # LinkFailureEnv — inject link failure
│   └── reward.py               # Reward v4: multi-objective adaptive
│
├── network/                    # Mô phỏng mạng
│   ├── topology.py             # Quản lý đồ thị mạng
│   ├── simulator.py            # M/M/1 queuing model (delay, utilization)
│   ├── scenario_config.py      # 8 scenarios + eval variants (netem-aware)
│   ├── feature_extractor.py    # Feature extraction cho Mininet mode
│   └── netem_noise.py          # NetemNoiseModel — thu hẹp train-test gap
│
├── training/                   # Scripts training & evaluation
│   ├── train.py                # Train: single | curriculum (v2, Softmax)
│   ├── evaluate.py             # So sánh DQN vs OSPF vs ECMP (simulation)
│   ├── evaluate_paper_grade.py # Evaluation 4 metrics: Delay/Tput/Loss/FCT
│   ├── api_server.py           # Flask API server cho DQN View
│   └── failure_experiment.py   # Thí nghiệm link failure & recovery (v6)
│
├── mn_env/                     # Mininet validation layer
│   ├── eval.py                 # Main evaluation script (v7)
│   ├── agent_runner.py         # AgentRunner: DQN + OSPF trên Mininet
│   ├── ryu_controller.py       # Ryu OpenFlow 1.3 controller
│   ├── topology_mininet.py     # FatTreeTopo (12 switch + 5 host)
│   ├── config.py               # Topology, scenarios, Ryu config
│   ├── congestion_manager.py   # iperf congestion stream management
│   ├── delay_prober.py         # Active delay probing (tc qdisc + OFP)
│   ├── delay_measurer.py       # Ping ICMP + iperf3 throughput
│   ├── flow_manager.py         # Flow rule install/verify qua Ryu REST
│   ├── net_setup.py            # MininetSession context manager
│   ├── scenario_injector.py    # tc netem injection (v5, không phá TCLink)
│   └── node_registry.py        # Canonical ↔ Mininet name mapping
│
├── backend/
│   └── app.py                  # Flask backend chính (port 5000)
│
├── frontend/                   # Vue.js 3 + Vite frontend
│   └── src/
│       ├── components/
│       │   ├── TopologyView.vue
│       │   ├── InfoPanel.vue
│       │   ├── analytics/
│       │   ├── control/
│       │   └── dqn/
│       └── App.vue
│
├── config/
│   ├── default.yaml            # Topology 12 node Fat-Tree
│   └── topology_8node.yaml     # Topology 8 node với bottleneck E
│
├── tests/
│   └── test_env.py             # Test suite (5 nhóm, 25+ tests)
│
├── utils/
│   ├── logger.py               # Shared logging utility
│   └── visualize.py            # Visualization (5 loại chart)
│
├── logs/
│   ├── training/               # Training logs (.log)
│   ├── simulation/             # Simulation evaluation (.csv, .json, .log)
│   └── mininet/                # Mininet evaluation (.csv, .json, .log)
│
├── saved_models/               # Trained model checkpoints (.pth)
├── results/                    # Biểu đồ kết quả
└── requirements.txt
```

---

## ⚙️ Yêu cầu hệ thống

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Python | ≥ 3.10 | |
| PyTorch | ≥ 2.0 | CPU đủ cho topology nhỏ |
| Node.js | ≥ 20.19.0 | Cho frontend |
| Mininet | ≥ 2.3 | Chỉ cần khi chạy validation thực |
| Ryu | 4.x | SDN controller cho Mininet |
| iperf / iperf3 | bất kỳ | Đo throughput trong Mininet |

---

## 🚀 Cài đặt

### 1. Clone repository

```bash
git clone <repository-url>
cd dqn-sdn-routing
```

### 2. Cài đặt Python dependencies

```bash
python -m venv venv
source venv/bin/activate       # Linux/macOS
# hoặc: venv\Scripts\activate  # Windows

pip install torch torchvision  # Cài theo pytorch.org
pip install -r requirements.txt
```

### 3. Cài đặt Frontend

```bash
cd frontend
npm install
cd ..
```

### 4. (Tuỳ chọn) Cài đặt Mininet + Ryu

```bash
# Ubuntu 20.04/22.04
sudo apt-get install mininet
pip install ryu
```

---

## 📖 Sử dụng

### Bước 1: Chạy test suite

```bash
python tests/test_env.py
# Tất cả 25+ tests phải PASS trước khi train
```

### Bước 2: Train model

```bash
# Curriculum Learning (KHUYẾN NGHỊ) — Softmax Exploration + Entropy Bonus
python training/train.py --strategy curriculum

# Train cho một scenario cụ thể
python training/train.py --strategy single --scenario bottleneck_E

# Dùng topology 8 node
python training/train.py --strategy curriculum --config config/topology_8node.yaml
```

**Scenarios có sẵn cho training:**

| Scenario | Mô tả |
|---|---|
| `normal` | Mạng bình thường, nhiễu nhỏ (20-40% util) |
| `bottleneck_E` | 1 nhánh Edge tắc nghẽn + switch-level spillover |
| `congestion_top` | 2 nhánh Edge congested + cross-link congestion |
| `congestion_crosslink` | Core cross-links bị tắc |
| `link_failure_EC` | Link Edge→Core degraded (>100% util) |
| `high_load` | Tải cao toàn mạng, 1 nhánh hot spot |
| `netem_bottleneck_E` | Bottleneck kiểu tc netem (constant delay) |
| `netem_congestion_top` | Congestion kiểu tc netem |
| `netem_link_failure_EC` | Failure kiểu tc netem |

### Bước 3: Đánh giá mô phỏng

```bash
# So sánh DQN vs OSPF vs ECMP (200 episodes/scenario)
python training/evaluate.py

# Paper-grade evaluation: Delay + Throughput + Packet Loss + FCT
python training/evaluate_paper_grade.py
```

Output lưu tại `logs/simulation/` và `results/simulation/`.

### Bước 4: Thí nghiệm link failure

```bash
python training/failure_experiment.py
# Output: results/failure_recovery.png, results/failure_results.txt
```

### Bước 5: Đánh giá trên Mininet

```bash
# Terminal 1: Ryu controller
ryu-manager mn_env/ryu_controller.py --observe-links

# Terminal 2: Evaluation script (cần sudo)
sudo python mn_env/eval.py --scenarios bottleneck_E congestion_top link_failure_EC high_load --episodes 30
```

Output lưu tại `logs/mininet/`.

### Bước 6: Khởi động hệ thống web

```bash
# Terminal 1: Backend chính
python backend/app.py

# Terminal 2: DQN API server
python training/api_server.py

# Terminal 3: Frontend
cd frontend && npm run dev
```

Truy cập: **http://localhost:5173**

---

## 🤖 Thuật toán DQN

### State Space (81 chiều — 5 nhóm)

```
Nhóm A — Định vị (37D):
  visited_mask(12) | hop_count_norm(1) | position(12) | destination(12) | dist_to_dst_norm(1) - 1(missed)

Nhóm B — Neighbor features hiện tại (MAX_NEIGHBORS × 6 = 30D):
  [utilization, delay_norm, loss_rate, queue_pressure, is_valid, measured_delay_norm]

Nhóm C — Traffic history per neighbor (MAX_NEIGHBORS × 2 = 10D):
  [avg_util_3step, is_congested]

Nhóm D — Global path estimate (1D):
  [est_delay_to_dst_norm]  — Dijkstra trên current stats

Nhóm E — Episode budget (2D):
  [step_progress, remaining_delay_budget_norm]
```

### Reward Function (Multi-Objective Adaptive v4)

```
Normal step:
  R = w_d × R_delay + w_l × R_loss + w_p × R_progress + R_queue + HOP_PENALTY

  R_delay    = -clip(delay / max_delay, 0, 1) - quadratic_excess     ∈ [-1.5, 0]
  R_loss     = nonlinear loss penalty                                 ∈ [-1.0, 0]
  R_progress = (prev_dist - curr_dist) / max_delay                   ∈ [-1.0, 1.0]
  HOP_PENALTY = -0.12 (mỗi hop)

Adaptive weights (phase transition tại 40%):
  Phase 1 (0-40%):  w_d=0.15, w_l=0.05, w_p=0.80  ← học đến đích
  Phase 2 (40-100%): w_d=0.50, w_l=0.30, w_p=0.20  ← optimize chất lượng

Arrived bonus:
  R = 5.0 + delay_bonus(max 3.0) + loss_bonus(max 2.0) + hop_bonus
  hop_bonus: +2.0 (4 hops optimal), 0 (5 hops), -1.5 (6+ hops)

Special events:
  Loop    : -10.0
  Timeout : -8.0
```

### Softmax Exploration (thay thế Epsilon-Greedy)

```python
P(a) = exp(Q(a) / T) / Σ_valid exp(Q(a') / T)

# Ví dụ: Q(E2)=5.0, Q(E3)=4.8, Q(E1)=2.0 với T=1.0
# → P(E2)=45%, P(E3)=40%, P(E1)=15%
# → Agent học phân biệt, không collapse vào một action
```

### Entropy Bonus trong Loss

```
Loss = TD_loss + entropy_coef × H(π)
H(π) = -Σ P(a|s) log P(a|s)

entropy_coef: 0.030 → 0.005 (giảm dần theo episode)
Tác dụng: phạt policy quá "tự tin" → duy trì đa dạng
```

### Curriculum Learning (5 Phases)

```
0%  – 30%  → Phase 1 Foundation  : normal only
30% – 50%  → Phase 2 Awareness   : + bottleneck_E
50% – 70%  → Phase 3 Adaptation  : + congestion_top, congestion_crosslink, bursty
70% – 85%  → Phase 4 Resilience  : + link_failure_EC, netem scenarios
85% – 100% → Phase 5 Mastery     : tất cả scenarios
```

### Hyperparameters chính (default.yaml)

| Tham số | Giá trị |
|---|---|
| γ (gamma) | 0.95 |
| Temperature start/end/decay | 2.0 / 0.15 / 0.9997 |
| Entropy coef start/end | 0.030 / 0.005 |
| Learning rate | 0.0003 |
| Batch size | 128 |
| Buffer capacity | 100,000 |
| Target update frequency | 500 steps |
| Hidden layers | [256, 128] với LayerNorm |
| PER alpha / beta | 0.6 / 0.4→1.0 |
| Training episodes | 18,000 |

---

## 🌐 Môi trường & Scenarios

### Topology 12 Node (default.yaml)

```
SRC ──(2ms,8M)──► E1 ──(3ms,6M)──► C1 ──(1ms,4M)──► C2 ──(2ms,6M)──► A1 ──(1.5ms,8M)──► DST
 │               E1 ──(4ms,6M)──► C2                C2 ──(2ms,6M)──► A2 ──(1.5ms,8M)──►  │
 ├──(2.5ms,8M)──► E2 ──(4ms,6M)──► C1               C3 ──(2ms,6M)──► A2                   │
 │               E2 ──(3ms,6M)──► C2               C3 ──(3ms,6M)──► A3 ──(1.5ms,8M)──►  │
 │               E2 ──(4ms,6M)──► C3               C4 ──(2ms,6M)──► A3                    │
 └──(3ms,8M)───► E3 ──(3ms,6M)──► C3
                 E3 ──(4ms,6M)──► C4
```

Bottleneck chính: links E→C với bandwidth 6 Mbps.

### SDNRoutingEnv (Gymnasium)

- **observation_space**: Box(-1, 1, shape=(81,), float32)
- **action_space**: Discrete(12) — số lượng node
- **max_steps**: 20 bước/episode
- Hỗ trợ **action masking** — chỉ chọn neighbors hợp lệ
- **Netem-aware scenarios** — thu hẹp distribution shift giữa simulation và Mininet

### Mininet Topology (mn_env)

```
12 switches (E1-E3, C1-C4, A1-A3) + 5 hosts (h_src, h_dst, h_cg1, h_cg2, h_cg3)
Controller: Ryu OpenFlow 1.3
Congestion: iperf UDP streams (4.5M – 5.5M trên link 6M)
Delay measurement: DelayProber (tc qdisc + OFP stats hybrid)
```

---

## 📊 Kết quả thực nghiệm

### Mininet Evaluation (30 episodes/scenario)

| Scenario | DQN Delay | OSPF Delay | ΔOSPF | DQN Tput | OSPF Tput | ΔTput |
|---|---|---|---|---|---|---|
| KC1: Edge Bottleneck | 11.04 ms | 16.93 ms | **+34.8%** | 6.21 Mbps | 2.34 Mbps | +165.7% |
| KC2: Multi-path Congestion | 11.02 ms | 15.27 ms | **+27.8%** | 5.03 Mbps | 3.42 Mbps | +47.0% |
| KC3: Edge-Core Link Failure | 11.56 ms | 29.75 ms | **+61.1%** | 6.17 Mbps | 0.45 Mbps | **+1287%** |
| KC4: High Load | 11.99 ms | 18.03 ms | **+33.5%** | 6.06 Mbps | 4.38 Mbps | +38.4% |

**DQN packet loss = 0% trên 3/4 scenarios; OSPF lên đến 14.7% trong KC3.**

### Simulation Evaluation (200 episodes/scenario)

| Scenario | DQN vs OSPF | DQN vs ECMP |
|---|---|---|
| bottleneck_E | +65.6% | +51.2% |
| congestion_top | +59.0% | +60.0% |
| link_failure_EC | +67.4% | +53.1% |
| high_load | +19.6% | +14.5% |

### Nhận xét

DQN vượt trội OSPF rõ ràng trong các scenario có thay đổi động (congestion, link failure). Trong kịch bản bình thường hoặc tải cao đều đặn, DQN ngang bằng hoặc nhỉnh hơn OSPF nhờ nhận biết được utilization thực tế thay vì chỉ dùng base delay tĩnh. OSPF thất bại nặng trong KC3 vì không nhận ra link failure — DQN tự động chuyển sang nhánh khác ngay từ đầu.

---

## 🖥️ Giao diện Web

### 4 views chính

**1. Live Monitoring** — Sơ đồ mạng real-time (Vis.js), node/link status, throughput cập nhật mỗi 3 giây, click để xem chi tiết.

**2. DQN Routing** — Animated topology với packet di chuyển theo đường DQN, so sánh trực tiếp DQN vs OSPF, bar chart phân phối delay qua 100 episodes, pie chart tỉ lệ chọn đường.

**3. Control Panel** — Toggle device/link online/offline, điều chỉnh bandwidth & delay & packet loss, action history real-time.

**4. Analytics Dashboard** — Embed Grafana panels cho CPU, memory, throughput; time range picker; multi-dashboard support.

---

## 🔌 API Reference

### Backend chính (Port 5000)

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/network/status` | Trạng thái toàn mạng |
| POST | `/api/control/device/{name}/toggle` | Bật/tắt thiết bị |
| POST | `/api/control/link/{id}/toggle` | Bật/tắt link |
| PUT | `/api/control/link/{id}/update` | Cập nhật bandwidth |
| GET | `/api/control/actions/history` | Lịch sử thao tác |

**WebSocket Events:** `initial_state`, `network_batch_update`, `host_updated`, `switch_updated`, `link_updated`

### DQN API Server (Port 5001)

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/api/dqn/topology` | Cấu trúc topology |
| GET | `/api/dqn/compare?scenario=&episodes=` | So sánh DQN vs OSPF |
| GET | `/api/dqn/live_episode?scenario=` | Chạy 1 episode chi tiết với Q-values |
| GET | `/api/dqn/scenarios` | Danh sách scenarios và trạng thái model |

### Ryu Controller API (Port 8080, Mininet only)

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/dqn/status` | Switch count, links known, host ports |
| POST | `/dqn/install_path` | Cài DQN flow rules (priority 220) |
| POST | `/dqn/install_ospf_path` | Cài OSPF flow rules (priority 210) |
| GET | `/dqn/link_stats` | OFP port stats: utilization, tx_mbps |
| POST | `/dqn/clear_icmp_flows` | Xóa ICMP/TCP flows (giữ background) |
| POST | `/dqn/install_congestion_flow` | Cài UDP congestion flow |

---

## 🧪 Testing

```bash
# Chạy toàn bộ test suite
python tests/test_env.py

# Test groups:
# [Group 1] Topology Tests        (2 tests)
# [Group 2] Environment & State   (12 tests)
# [Group 3] Reward Tests          (6 tests)
# [Group 4] Curriculum Tests      (3 tests)
# [Group 5] Baseline Tests        (2 tests)
```

---

## 📦 Dependencies chính

**Python:** `torch`, `gymnasium`, `numpy`, `flask`, `flask-socketio`, `flask-cors`, `matplotlib`, `pyyaml`, `requests`

**JavaScript:** `vue` 3.x, `vis-network`, `socket.io-client`, `axios`, `vite`

**Mininet:** `mininet`, `ryu`, `iperf`, `iperf3` (Ubuntu)

---

## 📝 Ghi chú phát triển

### Thêm scenario training mới

1. Thêm builder vào `network/scenario_config.py` (hàm `build_<tên>()`)
2. Đăng ký vào `SCENARIO_BUILDERS` và `RANDOM_WEIGHTS`
3. Thêm vào phase schedule trong `training/train.py → _get_scenario_for_episode()`
4. (Tuỳ chọn) Thêm eval variant `build_<tên>_eval()` và `EVAL_SCENARIO_MAP`

### Thêm scenario Mininet mới

1. Thêm entry vào `SCENARIOS` trong `mn_env/config.py` với `netem_delays`, `host_netem`, `congestion_flows`
2. Thêm `congested_edges` / `failed_edges` cho topology visualizer trong `utils/visualize.py`
3. Chạy: `sudo python mn_env/eval.py --scenarios <tên_mới> --episodes 30`

### Quan trọng khi dùng ScenarioInjector (Mininet)

`ScenarioInjector` v5 dùng `tc qdisc change` thay vì `del + add` để không phá vỡ bandwidth limit của TCLink. Nếu muốn thêm delay trên switch, luôn dùng `change` với handle hiện có.

### Debug với Diagnostic Tool

```bash
# Kiểm tra convergence của training
# Trong training log, tìm [Diversity] và [Q@SRC]:
#   ✅ Good diversity  → agent học tốt
#   ⚠️ Collapse risk   → tăng entropy_coef hoặc kiểm tra reward function

# Kiểm tra Mininet congestion
# Trong eval.py log, tìm [Congestion] Max util:
#   > 0.75 → congestion đang hoạt động
#   < 0.50 → congestion stream có thể bị chết
```

---

## 📄 License

Dự án được phát triển phục vụ mục đích học thuật và nghiên cứu.

---

<div align="center">
Made with ❤️ using Deep Reinforcement Learning + SDN
</div>