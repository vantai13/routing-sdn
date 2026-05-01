#!/usr/bin/env python
"""
diagnose_dqn.py — Verify DQN observation contains link state info.

Chạy: cd ~/routing-sdn/routing-sdn && python diagnose_dqn.py
"""
import sys, os, yaml
sys.path.insert(0, '.')
import numpy as np

with open('config/default.yaml') as f:
    cfg = yaml.safe_load(f)

from env.sdn_env import SDNRoutingEnv
env = SDNRoutingEnv(cfg)
obs1 = env.reset()
print(f"\n=== State shape: {obs1.shape} ===")
print(f"State preview (first 20): {obs1[:20]}")

# Find E1-C1 link
sim = env.simulator
e1c1_key = None
for key in sim.link_states.keys():
    if set(key) == {'E1', 'C1'}:
        e1c1_key = key
        break

print(f"\n=== Link E1-C1 key: {e1c1_key} ===")
ls = sim.link_states[e1c1_key]
print(f"  base_delay      : {ls.base_delay}")
print(f"  total_delay     : {ls.total_delay}")
print(f"  utilization     : {ls.utilization}")
print(f"  packet_loss_rate: {ls.packet_loss_rate}")
print(f"  bandwidth       : {ls.bandwidth}")

# Apply massive congestion
print("\n=== INJECTING CONGESTION ON E1-C1 ===")
ls.total_delay = 200.0  # x40 base
ls.queuing_delay = 200.0 - ls.base_delay
ls.utilization = 0.95
ls.packet_loss_rate = 0.3
print(f"  After: delay={ls.total_delay}ms, util={ls.utilization}, loss={ls.packet_loss_rate}")

# Get NEW observation
obs2 = env._get_observation()
print(f"\n=== Observation diff (post-congestion vs reset) ===")
diff = obs2 - obs1
nonzero = np.where(np.abs(diff) > 1e-6)[0]
print(f"  Number of changed dimensions: {len(nonzero)}")
print(f"  Changed indices: {nonzero[:30].tolist()}")
print(f"  Diff values    : {diff[nonzero[:30]].tolist()}")

if len(nonzero) == 0:
    print("\n  🚨 CRITICAL: Observation KHÔNG thay đổi sau khi inject congestion!")
    print("  → DQN không 'nhìn thấy' congestion → sẽ đi path cũ")
    print("  → Cần check phần B (link delays) trong _get_observation()")
else:
    print(f"\n  ✓ Observation thay đổi {len(nonzero)} dims → DQN có thể detect")

# Check failed link
print("\n=== TEST FAILED LINK ===")
sim._failed_links.add(e1c1_key)
obs3 = env._get_observation()
diff_f = obs3 - obs2
nz_f = np.where(np.abs(diff_f) > 1e-6)[0]
print(f"  Dimensions changed by failed_links: {len(nz_f)}")
if len(nz_f) == 0:
    print("  🚨 _failed_links KHÔNG ảnh hưởng observation!")

# Check action mask
mask = env.get_valid_action_mask()
print(f"\n=== Valid action mask at SRC ===")
print(f"  Mask: {mask}")
print(f"  Valid actions count: {mask.sum() if hasattr(mask, 'sum') else sum(mask)}")