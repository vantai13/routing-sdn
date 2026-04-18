# mn_env/__init__.py
"""
mn_env — Mininet Implementation Validation

Mục đích: Chứng minh SDN pipeline hoạt động thực tế.
Kết quả đánh giá DQN (performance) nằm ở training/evaluate.py.

Cách chạy:
  Terminal 1: ryu-manager mn_env/ryu_controller.py --observe-links
  Terminal 2: sudo python3 mn_env/demo.py
  Terminal 2: sudo python3 mn_env/demo.py --scenario core_congestion

Files:
  config.py           — topology và controller config
  topology_mininet.py — FatTreeTopo Mininet topology
  ryu_controller.py   — Ryu SDN controller OpenFlow 1.3
  net_setup.py        — MininetSession context manager
  flow_manager.py     — cài và verify flow rules
  delay_measurer.py   — đo delay bằng ping
  scenario_injector.py — inject tc netem delays
  demo.py             — main demo script
"""

# QUAN TRỌNG — Lưu ý về methodology:
# Trong simulation, bottleneck_E random chọn E1/E2/E3 mỗi episode
# để training tổng quát. Trong Mininet, chúng ta cố định E1 vì:
# (1) tc netem chỉ inject 1 scenario tĩnh trong 1 lần đo
# (2) Kết quả Mininet cần reproducible để viết vào paper
# (3) DQN policy học general → vẫn tránh được E1 khi E1 bị degrade
# → Đây là deliberate simplification, không phải inconsistency