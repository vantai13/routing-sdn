# mn_env/scenario_injector.py
"""
ScenarioInjector v5 — KHÔNG xóa tc qdisc trên switch interfaces.

BUG GỐC RỄ (v3 và v4):
========================
restore() chạy:
    for sw in [e1, e2, ...]:
        tc qdisc del dev {intf} root
        
Điều này XÓA TẤT CẢ tc qdisc bao gồm htb+netem mà Mininet TCLink
đã setup lúc tạo topology. Kết quả: tất cả link delay = 0ms.

FIX: 
  - KHÔNG BAO GIỜ chạy tc qdisc del trên switch interfaces
  - Chỉ inject/restore trên CONGESTION HOST interfaces
  - TCLink delays được giữ nguyên suốt đời sống của Mininet session

CÁCH DÙNG tc netem THÊM delay trên switch (nếu muốn):
  Thay vì: tc qdisc add dev e1-eth2 root netem delay 15ms
           (GHI ĐÈ root qdisc, XÓA htb+netem cũ)
  Dùng:    tc qdisc change dev e1-eth2 handle 10: netem delay 18ms
           (CHỈ THAY ĐỔI tham số netem, GIỮ htb parent)
  Handle 10: là handle mặc định Mininet gán cho netem child qdisc.
"""

import re
import time
from mn_env.config import SCENARIOS, CG_HOSTS


class ScenarioInjector:
    """
    Inject congestion effects. Chỉ thao tác trên congestion host interfaces.
    KHÔNG BAO GIỜ xóa tc qdisc trên switch interfaces.
    """

    def __init__(self):
        self._applied_hosts = []      # (host_name, intf_name) đã inject netem trên host
        self._modified_switches = []  # (sw_name, intf_name, original_delay) đã modify trên switch

    def inject(self, net, scenario: str) -> dict:
        """
        Inject congestion effects cho scenario.
        
        Hai cơ chế:
        1. host_netem: inject netem trên congestion host interface (luôn hoạt động)
        2. netem_delays: THAY ĐỔI delay trên switch interface (dùng tc qdisc change,
           KHÔNG xóa root qdisc → giữ TCLink bandwidth+delay cũ)
        """
        self.restore(net)

        cfg = SCENARIOS.get(scenario, SCENARIOS.get('normal', {}))
        host_netem = cfg.get('host_netem', {})
        netem_delays = cfg.get('netem_delays', {})

        if not host_netem and not netem_delays:
            return {'scenario': scenario, 'applied': 0, 'details': []}

        desc = cfg.get('description', '')
        print(f'  [Injector] Injecting "{scenario}": {desc}')

        details = []
        n_applied = 0

        # ═══ PHẦN 1: Host-side netem (luôn hoạt động, an toàn) ═══
        for host_name, params in host_netem.items():
            host = net.get(host_name)
            if host is None:
                continue

            delay_ms = params.get('delay_ms', 0)
            loss_pct = params.get('loss_pct', 0)
            if delay_ms <= 0 and loss_pct <= 0:
                continue

            intf = host.defaultIntf()
            if intf is None:
                continue

            intf_name = intf.name
            ok = self._apply_netem_on_host(host, intf_name, delay_ms, loss_pct)
            if ok:
                n_applied += 1
                self._applied_hosts.append((host_name, intf_name))
                detail = f'{host_name}/{intf_name}: +{delay_ms}ms'
                if loss_pct > 0:
                    detail += f', {loss_pct}% loss'
                details.append(detail)
                print(f'  [Injector]   {detail} ✓')

        # ═══ PHẦN 2: Switch-side delay change (dùng tc qdisc change) ═══
        # QUAN TRỌNG: Dùng `change` thay vì `add` hoặc `del+add`
        # `change` chỉ thay đổi tham số của netem qdisc hiện có
        # mà KHÔNG xóa htb parent (giữ bandwidth limit từ TCLink)
        for sw_name, neighbor_config in netem_delays.items():
            sw = net.get(sw_name.lower())
            if sw is None:
                continue

            for nb_name, params in neighbor_config.items():
                extra_delay_ms = params.get('delay_ms', 0)
                loss_pct = params.get('loss_pct', 0)
                if extra_delay_ms <= 0 and loss_pct <= 0:
                    continue

                nb_node = net.get(nb_name.lower())
                if nb_node is None:
                    continue

                intf_name = self._find_interface(sw, nb_node)
                if intf_name is None:
                    continue

                # Đọc delay hiện tại (từ TCLink)
                original_delay = self._read_current_netem_delay(sw, intf_name)

                # Tính delay mới = original + extra
                new_delay = original_delay + extra_delay_ms

                ok = self._change_netem_delay(sw, intf_name, new_delay, loss_pct)
                if ok:
                    n_applied += 1
                    self._modified_switches.append((sw_name.lower(), intf_name, original_delay))
                    detail = (f'{sw_name}/{intf_name}→{nb_name}: '
                             f'{original_delay:.0f}ms → {new_delay:.0f}ms (+{extra_delay_ms}ms)')
                    if loss_pct > 0:
                        detail += f', {loss_pct}% loss'
                    details.append(detail)
                    print(f'  [Injector]   {detail} ✓')
                else:
                    print(f'  [Injector]   {sw_name}/{intf_name}: change FAILED')

        print(f'  [Injector] Applied to {n_applied} interfaces')
        return {'scenario': scenario, 'applied': n_applied, 'details': details}

    def restore(self, net):
        """
        Khôi phục trạng thái ban đầu.
        
        QUAN TRỌNG: KHÔNG chạy `tc qdisc del` trên switch interfaces!
        Thay vào đó: `tc qdisc change` về delay ban đầu.
        """
        # Khôi phục switch interfaces về delay ban đầu
        for sw_name, intf_name, original_delay in self._modified_switches:
            sw = net.get(sw_name)
            if sw:
                self._change_netem_delay(sw, intf_name, original_delay, loss_pct=0)

        # Xóa netem trên congestion host interfaces (an toàn)
        for host_name, intf_name in self._applied_hosts:
            host = net.get(host_name)
            if host:
                host.cmd(f'tc qdisc del dev {intf_name} root 2>/dev/null; true')

        self._applied_hosts.clear()
        self._modified_switches.clear()

    def verify(self, net, scenario: str) -> dict:
        """Verify netem đã apply đúng."""
        checks = []
        all_ok = True

        # Verify host netem
        for host_name, intf_name in self._applied_hosts:
            host = net.get(host_name)
            if host is None:
                checks.append({'host': host_name, 'ok': False, 'reason': 'not found'})
                all_ok = False
                continue

            out = host.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
            has_netem = 'netem' in out and 'delay' in out
            actual_delay = -1
            m = re.search(r'delay\s+([\d.]+)ms', out)
            if m:
                actual_delay = float(m.group(1))

            ok = has_netem and actual_delay > 0
            status = '✓' if ok else '✗'
            print(f'  [Verify] {status} {host_name}/{intf_name}: netem {actual_delay}ms')
            checks.append({'host': host_name, 'interface': intf_name,
                          'actual_delay': actual_delay, 'ok': ok})
            if not ok:
                all_ok = False

        # Verify switch netem changes
        for sw_name, intf_name, original_delay in self._modified_switches:
            sw = net.get(sw_name)
            if sw is None:
                continue

            out = sw.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
            actual_delay = -1
            m = re.search(r'delay\s+([\d.]+)ms', out)
            if m:
                actual_delay = float(m.group(1))

            ok = actual_delay > original_delay
            status = '✓' if ok else '✗'
            print(f'  [Verify] {status} {sw_name}/{intf_name}: '
                  f'delay={actual_delay}ms (was {original_delay}ms)')
            checks.append({'switch': sw_name, 'interface': intf_name,
                          'actual_delay': actual_delay, 'ok': ok})
            if not ok:
                all_ok = False

        if not self._applied_hosts and not self._modified_switches:
            return {'all_ok': True, 'checks': []}

        return {'all_ok': all_ok, 'checks': checks}

    # ── Private helpers ──────────────────────────────────────

    def _find_interface(self, sw_node, nb_node) -> str:
        """Tìm interface của sw nối tới nb."""
        try:
            connections = sw_node.connectionsTo(nb_node)
            if connections:
                return connections[0][0].name
        except Exception:
            pass
        return None

    def _read_current_netem_delay(self, sw, intf_name: str) -> float:
        """Đọc delay hiện tại từ tc netem trên interface."""
        out = sw.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
        m = re.search(r'delay\s+([\d.]+)ms', out)
        if m:
            return float(m.group(1))
        return 0.0

    def _change_netem_delay(self, sw, intf_name: str,
                            delay_ms: float, loss_pct: float = 0) -> bool:
        """
        Thay đổi delay trên netem qdisc ĐÃ TỒN TẠI (từ TCLink).
        
        Dùng `tc qdisc change` thay vì `tc qdisc add/replace`.
        `change` chỉ modify tham số, KHÔNG xóa/tạo lại qdisc structure.
        → Giữ nguyên htb parent (bandwidth limit) từ TCLink.
        
        Mininet TCLink tạo structure:
          root: htb (handle 5:)
            └─ class 5:1 (rate=6mbit)
                └─ netem (handle 10:) delay 3ms
        
        `tc qdisc change dev X handle 10: netem delay 18ms`
        → Chỉ thay delay trong netem, htb vẫn giữ rate=6mbit.
        """
        jitter_ms = max(1, int(delay_ms * 0.08)) if delay_ms > 5 else 0

        # Tìm netem handle
        out = sw.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
        handle_match = re.search(r'qdisc netem (\w+):', out)
        if not handle_match:
            # Không có netem qdisc → không thể change
            print(f'  [Injector] ⚠ No existing netem on {intf_name}, cannot change')
            return False

        handle = handle_match.group(1)

        # Build change command
        cmd_parts = [f'tc qdisc change dev {intf_name} handle {handle}: netem']
        cmd_parts.append(f'delay {delay_ms}ms')
        if jitter_ms > 0:
            cmd_parts.append(f'{jitter_ms}ms')
        if loss_pct > 0:
            cmd_parts.append(f'loss {loss_pct}%')

        cmd = ' '.join(cmd_parts)
        result = sw.cmd(f'{cmd} 2>&1')

        # Verify
        check = sw.cmd(f'tc qdisc show dev {intf_name} 2>/dev/null')
        m = re.search(r'delay\s+([\d.]+)ms', check)
        if m:
            actual = float(m.group(1))
            # Cho phép sai số nhỏ do jitter
            if abs(actual - delay_ms) < 5:
                return True

        if result.strip():
            print(f'  [Injector] tc change error: {result.strip()[:100]}')
        return False

    def _apply_netem_on_host(self, host, intf: str,
                              delay_ms: int, loss_pct: float = 0) -> bool:
        """Apply tc netem trên HOST interface."""
        host.cmd(f'tc qdisc del dev {intf} root 2>/dev/null; true')

        jitter_ms = max(1, int(delay_ms * 0.1))
        cmd_parts = [f'tc qdisc add dev {intf} root netem']
        if delay_ms > 0:
            cmd_parts.append(f'delay {delay_ms}ms {jitter_ms}ms')
        if loss_pct > 0:
            cmd_parts.append(f'loss {loss_pct}%')

        cmd = ' '.join(cmd_parts)
        host.cmd(f'{cmd} 2>&1')

        check = host.cmd(f'tc qdisc show dev {intf} 2>/dev/null')
        return 'netem' in check