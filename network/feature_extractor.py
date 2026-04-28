# network/feature_extractor.py
"""
FeatureExtractor — FIX 4: Switch-level load estimation cho host links.

THAY ĐỔI SO VỚI PHIÊN BẢN CŨ:
================================
1. _get_mininet_features(): Khi link là host link (SRC→E, A→DST),
   ước tính utilization từ switch load thay vì báo 0.1 cố định.
   
2. Thêm _get_switch_load_features(): Tính utilization "hiệu quả"
   cho host links bằng cách nhìn max utilization của switch outgoing ports.
   
   Ví dụ: SRC→E1, switch E1 có E1→C1 util=0.97
   → utilization_effective(SRC→E1) ≈ 0.97 * dampening_factor
   → Agent thấy "đi qua E1 = đi qua switch bận"

TẠI SAO CẦN FIX NÀY:
  FeatureExtractor cũ: host links (SRC→E) luôn trả về utilization=0.1
  Vì OFP không thấy traffic trên host links (congestion iperf không qua SRC).
  Nhưng switch E1 ĐANG BỊ TẢI → mọi packet qua E1 bị chậm.
  
  Fix: "inherit" switch load cho host links.
"""

import numpy as np
import requests
from typing import Optional


# FIX 4: Map switch → outgoing link keys (cho Mininet mode)
_SWITCH_OUTGOING_KEYS = {
    'E1': ['E1->C1', 'E1->C2'],
    'E2': ['E2->C1', 'E2->C2', 'E2->C3'],
    'E3': ['E3->C3', 'E3->C4'],
    'A1': ['A1->DST'],
    'A2': ['A2->DST'],
    'A3': ['A3->DST'],
}

# FIX 4: Dampening factor cho switch spillover
# Khi switch E1 có outgoing util=0.97, SRC→E1 effective util = 0.97 * 0.7 = 0.68
# Tại sao 0.7? Vì ingress traffic bị ảnh hưởng ít hơn outgoing (prioritization)
SPILLOVER_FACTOR = 0.7

# ═══════════════════════════════════════════════════════════════
# FIX: Unified M/M/1 Queuing Model
# ═══════════════════════════════════════════════════════════════
# TRƯỚC ĐÂY (BUG):
#   - simulator.py: cap 8.0, formula rho/(1-rho)
#   - _get_mininet_features: cap 15.0, formula rho/(1-rho)
#   - _get_host_link_features: cap 4.0, formula rho^1.5/(1-rho)
#
# SAU KHI FIX:
#   - TẤT CẢ dùng CHUNG: cap 8.0, formula rho/(1-rho)
#   - Đồng nhất với simulator.py (ground truth)
#   - Đảm bảo simulation ↔ Mininet transition không có mismatch
#
# LÝ DO CHỌN 8.0:
#   - Đã được validate trong simulator
#   - Phù hợp với Mininet queue=15 packets: max_queuing = 15*1500*8/6M ≈ 30ms
#   - Cap 8.0 < 30ms → conservative, tốt cho training
MAX_QUEUING_FACTOR = 8.0  # unified cap


class FeatureExtractor:
    """
    Trích xuất features từ 2 nguồn với cùng interface.
    FIX 4: Switch-level load estimation cho host links.
    """
    
    def __init__(self, config: dict, topology, mode: str = 'sim',
                 ryu_url: str = 'http://localhost:8080',
                 use_ema: bool = True):
        self.config   = config
        self.topology = topology
        self.mode     = mode
        self.ryu_url  = ryu_url
        self.use_ema  = use_ema  # FIX: Control EMA smoothing (disable in eval)
        
        norm = config['normalization']
        self.MAX_DELAY  = norm['max_delay_ms']
        self.MAX_BW     = norm['max_bw_mbps']
        self.MAX_JITTER = norm.get('max_jitter_ms', 50.0)
        
        self._cached_stats = {}
        self._cache_ts     = 0.0
        self._cache_ttl    = 2.0
        
        self._link_bw = {
            (s, d): info['base_bw']
            for (s, d), info in topology.link_info.items()
        }
        self._delay_prober = None

        
    def get_link_features(self, src: str, dst: str) -> dict:
        if self.mode == 'sim':
            return self._get_sim_features(src, dst)
        else:
            return self._get_mininet_features(src, dst)
    
    def _get_sim_features(self, src: str, dst: str) -> dict:
        if not hasattr(self, '_simulator'):
            return self._null_features()
            
        state = self._simulator.link_states.get((src, dst))
        if state is None:
            return self._null_features()
        
        return {
            'delay_norm'  : float(np.clip(state.total_delay / self.MAX_DELAY, 0, 1)),
            'utilization' : float(np.clip(state.utilization, 0, 1)),
            'loss_rate'   : float(np.clip(state.packet_loss_rate, 0, 1)),
            'jitter_norm' : float(np.clip(state.jitter / self.MAX_JITTER, 0, 1)),
            'is_valid'    : 1.0,
            'measured_delay_norm' : float(np.clip(state.total_delay / self.MAX_DELAY, 0, 1)),
        }
    
    def _get_mininet_features(self, src: str, dst: str) -> dict:
        """
        FIX 4: Improved Mininet feature extraction.
        
        Host links (SRC→E, A→DST): dùng switch-level load estimation
        thay vì cố định utilization=0.1
        """
        import time
        
        now = time.time()
        if now - self._cache_ts > self._cache_ttl:
            self._refresh_cache()
        
        key = f'{src}->{dst}'
        stats = self._cached_stats.get(key)
        
        if stats is None:
            # FIX 4: Phân biệt host links vs unknown links
            if self._is_host_link(src, dst):
                return self._get_host_link_features(src, dst)
            return self._get_fallback_features(src, dst)
        
        link_bw = self._link_bw.get((src, dst), self.MAX_BW)
        utilization = float(np.clip(stats.get('utilization', 0.0), 0, 1))
        tx_mbps     = stats.get('tx_mbps', 0.0)
        drop_rate   = stats.get('drop_rate', 0.0)
        
        base_delay  = self.topology.link_info.get((src, dst), {}).get('base_delay', 5.0)
        
        rho = min(utilization, 0.999)
        if rho < 0.85:
            est_queuing = base_delay * rho / (1.0 - rho)
        else:
            raw_q = base_delay * rho / (1.0 - rho)
            est_queuing = min(raw_q, base_delay * MAX_QUEUING_FACTOR)  # unified: 8.0
            
        est_delay = base_delay + est_queuing

        if self._delay_prober is not None:
            measured_delay = self._delay_prober.get_link_delay(src, dst)
        else:
            measured_delay = est_delay
            
        return {
            'delay_norm'  : float(np.clip(est_delay / self.MAX_DELAY, 0, 1)),
            'utilization' : utilization,
            'loss_rate'   : float(np.clip(drop_rate, 0, 1)),
            'jitter_norm' : 0.0,
            'is_valid'    : 1.0,
            'measured_delay_norm' : float(np.clip(measured_delay / self.MAX_DELAY, 0, 1)),
        }
    
    def _is_host_link(self, src: str, dst: str) -> bool:
        """Kiểm tra link có phải host link không."""
        return src in ('SRC', 'DST') or dst in ('SRC', 'DST')
    
    def _get_host_link_features(self, src: str, dst: str) -> dict:
        """
        FIX 4: Feature extraction cho host links dùng switch-level load.
        
        Thay vì trả về utilization=0.1 cố định, ta "inherit" load từ switch.
        
        Ví dụ: SRC→E1
        - Switch E1 có max_outgoing_util = 0.97 (từ E1→C1)
        - effective_util(SRC→E1) = 0.97 * SPILLOVER_FACTOR = 0.68
        - Agent thấy "đi qua E1 = utilization 0.68" → khá cao → xem xét E2
        
        Ví dụ: SRC→E2
        - Switch E2 có max_outgoing_util = 0.05 (free)
        - effective_util(SRC→E2) = 0.05 * SPILLOVER_FACTOR = 0.035
        - Agent thấy "đi qua E2 = utilization 0.035" → rất thấp → ưu tiên
        """
        base_delay = self.topology.link_info.get((src, dst), {}).get('base_delay', 2.0)
        
        # Xác định switch liền kề
        if src == 'SRC':
            switch = dst  # SRC→E1 → switch là E1
        elif dst == 'DST':
            switch = src  # A1→DST → switch là A1
        else:
            return self._get_fallback_features(src, dst)
        
        # Tính switch load từ OFP cached stats
        switch_util = self._get_switch_max_util(switch)
        effective_util = switch_util * SPILLOVER_FACTOR
        
        # Ước tính delay dựa trên switch load
        # FIX: Dùng M/M/1 chuẩn, KHÔNG dùng rho^1.5
        # Unified với simulator và _get_mininet_features
        if effective_util >= 1.0:
            est_queuing = base_delay * MAX_QUEUING_FACTOR  # cap 8.0
        elif effective_util >= 0.98:
            est_queuing = base_delay * MAX_QUEUING_FACTOR * 0.9
        elif effective_util > 0.01:
            rho = min(effective_util, 0.99)
            est_queuing = base_delay * rho / (1.0 - rho)  # M/M/1 chuẩn
            est_queuing = min(est_queuing, base_delay * MAX_QUEUING_FACTOR)
        else:
            est_queuing = 0.0
        
        est_delay = base_delay + est_queuing
        
        # Measured delay từ DelayProber (nếu có)
        if self._delay_prober is not None:
            measured_delay = self._delay_prober.get_link_delay(src, dst)
        else:
            measured_delay = est_delay
        
        return {
            'delay_norm'  : float(np.clip(est_delay / self.MAX_DELAY, 0, 1)),
            'utilization' : float(np.clip(effective_util, 0, 1)),
            'loss_rate'   : 0.0,
            'jitter_norm' : 0.0,
            'is_valid'    : 1.0,
            'measured_delay_norm' : float(np.clip(measured_delay / self.MAX_DELAY, 0, 1)),
        }
    
    def _get_switch_max_util(self, switch_name: str) -> float:
        """
        FIX 4: Tính max outgoing utilization của switch từ cached OFP stats.
        """
        out_keys = _SWITCH_OUTGOING_KEYS.get(switch_name, [])
        max_util = 0.0
        for key in out_keys:
            stats = self._cached_stats.get(key)
            if stats is not None:
                max_util = max(max_util, stats.get('utilization', 0.0))
        return max_util
    
    def _get_fallback_features(self, src: str, dst: str) -> dict:
        base_delay = self.topology.link_info.get((src, dst), {}).get('base_delay', 5.0)
        if self._delay_prober is not None:
            measured = self._delay_prober.get_link_delay(src, dst)
        else:
            measured = base_delay
        return {
            'delay_norm'  : float(np.clip(base_delay / self.MAX_DELAY, 0, 1)),
            'utilization' : 0.1,
            'loss_rate'   : 0.0,
            'jitter_norm' : 0.0,
            'is_valid'    : 1.0,
            'measured_delay_norm' : float(np.clip(measured / self.MAX_DELAY, 0, 1)),
        }
    
    def _null_features(self) -> dict:
        return {
            'delay_norm'  : 0.0,
            'utilization' : 0.0,
            'loss_rate'   : 0.0,
            'jitter_norm' : 0.0,
            'is_valid'    : 0.0,
            'measured_delay_norm' : 0.0,
        }
    
    def _refresh_cache(self):
        import time as _time
        EMA_ALPHA = 0.35
        try:
            resp = requests.get(f'{self.ryu_url}/dqn/link_stats', timeout=2.0)
            if resp.status_code == 200:
                raw_stats = resp.json()
                for key, new_val in raw_stats.items():
                    old = self._cached_stats.get(key)
                    has_history = (
                        old is not None
                        and 'utilization' in old
                        and old.get('fresh', False)
                    )
                    # FIX: Only apply EMA smoothing in training mode.
                    # In eval (use_ema=False), use raw OFP stats immediately
                    # to avoid signal degradation over time.
                    if self.use_ema and has_history:
                        new_val['utilization'] = (
                            EMA_ALPHA * new_val['utilization']
                            + (1 - EMA_ALPHA) * old['utilization']
                        )
                        new_val['tx_mbps'] = (
                            EMA_ALPHA * new_val.get('tx_mbps', 0.0)
                            + (1 - EMA_ALPHA) * old.get('tx_mbps', 0.0)
                        )
                    self._cached_stats[key] = new_val
                self._cache_ts = _time.time()
        except Exception:
            pass
    
    def set_simulator(self, simulator):
        self._simulator = simulator

    def set_delay_prober(self, prober):
        self._delay_prober = prober    
    
    def set_mode(self, mode: str):
        assert mode in ('sim', 'mininet')
        self.mode = mode
        if mode == 'mininet':
            self._cache_ts = 0.0