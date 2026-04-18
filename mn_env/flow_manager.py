# mn_env/flow_manager.py
"""
FlowManager — cài đặt và xác minh flow rules qua Ryu REST API.

GIAI ĐOẠN 1 FIX:
- clear() giờ gọi /dqn/clear_icmp_flows thay vì xóa tất cả qua ovs-ofctl
  → Giữ lại background iperf flow (priority=100)
  → Chỉ xóa ICMP DQN/OSPF flows (priority >= 200)
- install() gọi /dqn/install_path (DQN, priority=220) mặc định
- Thêm install_ospf() gọi /dqn/install_ospf_path (OSPF, priority=210)
"""

import time
import subprocess
import requests
from mn_env.config import RYU_BASE_URL, FLOW_WAIT_S


class FlowManager:
    """
    Quản lý việc cài và xác minh flow rules.

    Changes từ version cũ:
    - clear() dùng Ryu REST API /dqn/clear_icmp_flows thay vì ovs-ofctl
    - Thêm install_ospf() cho OSPF path với priority=210
    """

    DST_IP = '10.0.0.2'

    def install(self, path: list) -> bool:
        """
        Gọi Ryu API để cài DQN flow rules (priority=220).
        Tự động retry một lần nếu thất bại.
        """
        for attempt in range(2):
            try:
                resp = requests.post(
                    f'{RYU_BASE_URL}/dqn/install_path',
                    json={'path': path},
                    timeout=30
                )
                result = resp.json()
                if result.get('success'):
                    return True
                if attempt == 0:
                    print(f'  [FlowMgr] install attempt 1 failed, retrying... '
                          f'errors={result.get("errors", [])}')
                    time.sleep(0.5)
            except Exception as e:
                print(f'  [FlowMgr] install error: {e}')
                time.sleep(0.5)
        return False

    def install_ospf(self, path: list) -> bool:
        """
        Cài OSPF flow rules với priority=210.

        FIX 2B: Endpoint riêng cho OSPF, priority thấp hơn DQN (220).
        Nếu cả hai flows cùng tồn tại, OVS match DQN (p=220) trước.
        Trong eval.py, chúng ta clear_icmp giữa hai lần đo → isolation
        hoàn toàn, không phụ thuộc vào priority logic.
        """
        for attempt in range(2):
            try:
                resp = requests.post(
                    f'{RYU_BASE_URL}/dqn/install_ospf_path',
                    json={'path': path},
                    timeout=10
                )
                result = resp.json()
                if result.get('success'):
                    return True
                if attempt == 0:
                    print(f'  [FlowMgr] ospf install attempt 1 failed, retrying...')
                    time.sleep(0.5)
            except Exception as e:
                print(f'  [FlowMgr] ospf install error: {e}')
                time.sleep(0.5)
        return False

    def clear(self) -> bool:
        """
        Xóa CHỈ ICMP flows (priority >= 200) qua Ryu REST API.

        FIX 2B: Thay vì dùng ovs-ofctl xóa theo priority hardcode,
        gọi endpoint /dqn/clear_icmp_flows để controller xử lý.

        Tại sao dùng REST thay vì ovs-ofctl trực tiếp?
        1. Consistent — controller biết chính xác flows nào nó đã install
        2. Không xóa nhầm background iperf flow (priority=100)
        3. Không cần hardcode priority string trong ovs-ofctl command

        Giữ fallback ovs-ofctl nếu Ryu không available.
        """
        # Thử Ryu REST trước
        try:
            resp = requests.post(
                f'{RYU_BASE_URL}/dqn/clear_icmp_flows',
                timeout=5
            )
            result = resp.json()
            if result.get('success'):
                return True
        except Exception:
            pass

        # Fallback: ovs-ofctl xóa priority 220 và 210
        print('  [FlowMgr] Ryu unavailable, falling back to ovs-ofctl')
        for dpid in self._get_all_dpids():
            try:
                for priority in ['220', '210']:
                    subprocess.run([
                        'ovs-ofctl', '-O', 'OpenFlow13', 'del-flows',
                        dpid, f'priority={priority}'
                    ], timeout=3.0, capture_output=True)
            except Exception as e:
                print(f'  [FlowMgr] clear error on {dpid}: {e}')
        return True

    def _get_all_dpids(self) -> list:
        """Trả về list tên bridge OVS của tất cả switches."""
        switches = ['e1', 'e2', 'e3', 'c1', 'c2', 'c3', 'c4', 'a1', 'a2', 'a3']
        return [sw for sw in switches if self._bridge_exists(sw)]

    def _bridge_exists(self, br: str) -> bool:
        try:
            r = subprocess.run(
                ['ovs-vsctl', 'br-exists', br],
                capture_output=True, timeout=2.0
            )
            return r.returncode == 0
        except Exception:
            return False

    def wait_active(self, path: list, timeout: float = None) -> bool:
        """
        Poll OVS đến khi flow active.
        Kiểm tra cả priority 220 (DQN) lẫn 210 (OSPF).
        """
        if timeout is None:
            timeout = FLOW_WAIT_S

        switches = [n for n in path if n not in ('SRC', 'DST')]
        start    = time.time()

        while time.time() - start < timeout:
            if all(self._has_flow(sw) for sw in switches):
                elapsed = round(time.time() - start, 2)
                print(f'  [FlowMgr] ✓ Flows active sau {elapsed}s')
                return True
            time.sleep(0.1)

        for sw in switches:
            if not self._has_flow(sw):
                print(f'  [FlowMgr] ✗ {sw} chưa có flow sau {timeout}s')
                self._dump_flows(sw)
        return False

    def install_and_wait(self, path: list, timeout: float = None,
                         method: str = 'dqn') -> bool:
        """
        Cài flow + đợi active.

        Args:
            path   : list node names
            timeout: giây đợi
            method : 'dqn' (priority=220) hoặc 'ospf' (priority=210)
        """
        if method == 'ospf':
            ok = self.install_ospf(path)
        else:
            ok = self.install(path)

        if not ok:
            print(f'  [FlowMgr] ✗ install thất bại [{method}]: '
                  f'{" → ".join(path)}')
            return False
        return self.wait_active(path, timeout)

    # ── Private ──────────────────────────────────────────────────

    def _has_flow(self, sw_name: str) -> bool:
        """Kiểm tra switch có flow rule cho DST_IP không (bất kỳ priority)."""
        br = sw_name.lower()
        try:
            r = subprocess.run(
                ['ovs-ofctl', '-O', 'OpenFlow13', 'dump-flows', br],
                capture_output=True, text=True, timeout=3.0
            )
            return (self.DST_IP in r.stdout and 'actions=output' in r.stdout)
        except Exception:
            return False

    def _dump_flows(self, sw_name: str):
        """In flow table để debug."""
        br = sw_name.lower()
        try:
            r = subprocess.run(
                ['ovs-ofctl', '-O', 'OpenFlow13', 'dump-flows', br],
                capture_output=True, text=True, timeout=3.0
            )
            print(f'  [FlowMgr] {br} flows:\n{r.stdout[:400]}')
        except Exception as e:
            print(f'  [FlowMgr] dump_flows error: {e}')