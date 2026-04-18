# mn_env/node_registry.py
"""
NodeRegistry — Nguồn sự thật duy nhất cho tên node trong toàn dự án.

Quy tắc thiết kế:
  - Simulation/Topology layer luôn dùng CANONICAL names: 'SRC', 'DST', 'E1', 'C1'...
  - Mininet layer dùng MININET names: 'h_src', 'h_dst', 'e1', 'c1'...
  - Ryu/OpenFlow layer dùng DPID: integer 1, 2, 3...
  - Mọi translation đều đi qua class này, KHÔNG hardcode rải rác trong code

Cách dùng:
    from mn_env.node_registry import NodeRegistry
    reg = NodeRegistry()

    reg.to_mininet('SRC')   # → 'h_src'
    reg.to_mininet('E1')    # → 'e1'
    reg.to_canonical('e1')  # → 'E1'
    reg.is_host('SRC')      # → True
    reg.is_switch('E1')     # → True
    reg.net_get(net, 'E1')  # → Mininet switch object, tương đương net.get('e1')
    reg.net_get(net, 'SRC') # → Mininet host object, tương đương net.get('h_src')
"""


class NodeRegistry:
    """
    Registry ánh xạ tên canonical (topology) ↔ tên Mininet ↔ DPID.
    
    Canonical names: tên dùng trong config/default.yaml và toàn bộ
    simulation code — đây là "ngôn ngữ chung" của dự án.
    """

    # ── Mapping canonical → Mininet name ──────────────────────────
    # Host nodes: Mininet prefix 'h_' + lowercase
    # Switch nodes: lowercase
    _CANONICAL_TO_MININET = {
        'SRC': 'h_src',
        'DST': 'h_dst',
        'E1':  'e1',
        'E2':  'e2',
        'E3':  'e3',
        'C1':  'c1',
        'C2':  'c2',
        'C3':  'c3',
        'C4':  'c4',
        'A1':  'a1',
        'A2':  'a2',
        'A3':  'a3',
    }

    # Reverse mapping (tự động tạo)
    _MININET_TO_CANONICAL = {v: k for k, v in _CANONICAL_TO_MININET.items()}

    # Host nodes (không phải switch trong Mininet)
    _HOST_NODES = {'SRC', 'DST'}

    # Switch nodes (có DPID, có thể cài flow)
    _SWITCH_NODES = {'E1', 'E2', 'E3', 'C1', 'C2', 'C3', 'C4', 'A1', 'A2', 'A3'}

    def to_mininet(self, canonical: str) -> str:
        """
        Chuyển tên canonical → tên Mininet.
        
        Ví dụ: 'E1' → 'e1', 'SRC' → 'h_src'
        
        Raises KeyError nếu tên không tồn tại (fail fast, dễ debug).
        """
        if canonical not in self._CANONICAL_TO_MININET:
            raise KeyError(
                f"Unknown canonical node name: '{canonical}'. "
                f"Valid names: {sorted(self._CANONICAL_TO_MININET.keys())}"
            )
        return self._CANONICAL_TO_MININET[canonical]

    def to_canonical(self, mininet_name: str) -> str:
        """
        Chuyển tên Mininet → tên canonical.
        
        Ví dụ: 'e1' → 'E1', 'h_src' → 'SRC'
        """
        if mininet_name not in self._MININET_TO_CANONICAL:
            raise KeyError(
                f"Unknown Mininet node name: '{mininet_name}'. "
                f"Valid names: {sorted(self._MININET_TO_CANONICAL.keys())}"
            )
        return self._MININET_TO_CANONICAL[mininet_name]

    def net_get(self, net, canonical: str):
        """
        Wrapper an toàn cho net.get() — tự động translate tên.
        
        Thay vì: net.get('e1')    # dễ nhầm, phải nhớ lowercase
        Dùng:    reg.net_get(net, 'E1')  # dùng tên canonical, an toàn
        
        Returns None nếu node không tồn tại trong net (không crash).
        """
        mn_name = self.to_mininet(canonical)
        try:
            return net.get(mn_name)
        except KeyError:
            return None

    def is_host(self, canonical: str) -> bool:
        """True nếu node là host (SRC hoặc DST)."""
        return canonical in self._HOST_NODES

    def is_switch(self, canonical: str) -> bool:
        """True nếu node là switch (có DPID, có thể cài flow)."""
        return canonical in self._SWITCH_NODES

    def get_all_switches(self) -> list:
        """Trả về list tất cả canonical switch names."""
        return sorted(self._SWITCH_NODES)

    def get_all_hosts(self) -> list:
        """Trả về list tất cả canonical host names."""
        return sorted(self._HOST_NODES)

    def get_switch_pairs(self) -> list:
        """
        Trả về tất cả (canonical_src, canonical_dst) pairs
        mà cả hai đều là switch — dùng để lọc links có thể đo delay.
        """
        switches = self._SWITCH_NODES
        # Trả về list để caller filter theo topology thực tế
        return [(s, d) for s in switches for d in switches if s != d]


# Singleton — dùng chung toàn dự án
_registry = NodeRegistry()

def get_registry() -> NodeRegistry:
    """Trả về singleton NodeRegistry."""
    return _registry