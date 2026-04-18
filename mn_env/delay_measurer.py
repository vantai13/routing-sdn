# mn_env/delay_measurer.py
"""
DelayMeasurer — đo one-way delay (RTT/2) và TCP throughput trong Mininet.

GIAI ĐOẠN 1 FIX — Thêm measure_throughput() (FIX 3):

VẤN ĐỀ CŨ:
  Chỉ có measure() dùng ping ICMP RTT. Metric này volatile và không
  phản ánh đúng lợi thế của DQN (chọn đường ít congested).

TẠI SAO TCP THROUGHPUT TỐT HƠN:
  - DQN thấy utilization hiện tại → chọn đường ít congested
  - OSPF dùng base_delay tĩnh → có thể chọn đường đang congested
  - Khi đường congested, TCP throughput thấp (congestion control giảm rate)
  - Ping RTT chỉ đo 64-byte packet, không bị congestion ảnh hưởng nhiều
  - Throughput TCP phản ánh ĐÚNG sự khác biệt DQN vs OSPF

THÊM MỚI:
  - measure_throughput(): dùng iperf3 TCP, trả về Mbps
  - measure_both(): đo cả delay lẫn throughput trong một lần (tiết kiệm thời gian)
"""

import re
import time
import statistics
import json
from mn_env.config import (
    PING_COUNT, PING_WARMUP, PING_TIMEOUT_S, PING_INTERVAL_S
)


class DelayMeasurer:

    def __init__(self, session):
        """
        Args:
            session: MininetSession instance (đã started)
        """
        self.session = session
        self.net     = session.net
        self.h_src   = self.net.get('h_src')
        self.h_dst   = self.net.get('h_dst')

    def measure(self, n_warmup: int = None, n_measure: int = None) -> float:
        """
        Đo one-way delay: warmup → measure → median.

        Giả định: flow rules và routes đã được set đúng.

        Returns:
            median one-way delay (ms), -1.0 nếu thất bại
        """
        if n_warmup  is None: n_warmup  = PING_WARMUP
        if n_measure is None: n_measure = PING_COUNT

        dst_ip = self.h_dst.IP()

        # Warmup: kết quả bị bỏ
        self.h_src.cmd(
            f'ping -c {n_warmup} -W {PING_TIMEOUT_S} -q {dst_ip} >/dev/null 2>&1'
        )

        # Measure
        delays = []
        for i in range(n_measure):
            out = self.h_src.cmd(
                f'ping -c 1 -W {PING_TIMEOUT_S} {dst_ip} 2>/dev/null'
            )
            d = self._parse_rtt(out)
            if d > 0:
                delays.append(d)
            if i < n_measure - 1:
                time.sleep(PING_INTERVAL_S)

        if not delays:
            print(f'  [Measurer] ✗ Không có ping nào thành công (n={n_measure})')
            return -1.0

        success_rate = len(delays) / n_measure
        if success_rate < 0.5:
            print(f'  [Measurer] ⚠ Chỉ {len(delays)}/{n_measure} ping thành công')

        result = round(statistics.median(delays), 3)
        if result <= 0:
            return -1.0
        return result

    def measure_throughput(self, duration: int = 5) -> float:
        """
        Đo TCP throughput bằng iperf3.

        TẠI SAO TCP:
        TCP có congestion control (CUBIC/BBR) — khi link congested,
        TCP tự giảm sending rate. Throughput thấp = path bị nghẽn.
        Đây là lợi thế thực sự của DQN: chọn đường ít congested
        → TCP throughput cao hơn hẳn OSPF khi mạng tắc nghẽn.

        TẠI SAO iperf3:
        - iperf3 output JSON chuẩn, dễ parse
        - Đo bytes thực nhận được (sum_received), loại bỏ retransmit
        - Gần với real application performance hơn UDP throughput

        Args:
            duration: thời gian đo (giây), mặc định 5s
                     5s đủ để TCP ramp up và ổn định

        Returns:
            throughput (Mbps), -1.0 nếu thất bại
        """
        dst_ip = self.h_dst.IP()

        # Kill iperf3 cũ nếu còn chạy
        self.h_dst.cmd('pkill -f iperf3 2>/dev/null; true')
        self.h_src.cmd('pkill -f iperf3 2>/dev/null; true')
        time.sleep(0.3)

        # Start iperf3 server ở daemon mode
        self.h_dst.cmd('iperf3 -s -D 2>/dev/null')
        time.sleep(0.5)  # đợi server sẵn sàng

        # Chạy iperf3 client, output JSON
        # -J: JSON output
        # -t: duration
        # Không dùng -P (parallel streams) để kết quả ổn định hơn
        out = self.h_src.cmd(
            f'iperf3 -c {dst_ip} -t {duration} -J 2>/dev/null'
        )

        # Kill server
        self.h_dst.cmd('pkill -f iperf3 2>/dev/null; true')

        # Parse JSON output
        try:
            data = json.loads(out)
            # sum_received = bytes thực sự nhận được (sau TCP retransmit)
            # Đây là metric đúng — không tính overhead retransmit
            bps = data['end']['sum_received']['bits_per_second']
            mbps = round(bps / 1e6, 3)
            return mbps
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            # iperf3 có thể fail nếu chưa cài hoặc connection error
            print(f'  [Measurer] iperf3 parse error: {e}')
            print(f'  [Measurer] Raw output (first 200 chars): {out[:200]}')
            return -1.0

    def measure_both(self, n_warmup: int = 3, n_measure: int = 5,
                     throughput_duration: int = 5) -> dict:
        """
        Đo cả delay (ping) và throughput (iperf3 TCP) trong một lần.

        Thứ tự: delay trước, throughput sau.
        Lý do: ping nhẹ, không ảnh hưởng flow state;
                iperf3 tạo nhiều traffic có thể làm delay measurement
                tiếp theo không chính xác.

        Returns:
            dict với keys: 'delay_ms', 'throughput_mbps'
            Giá trị -1.0 nếu đo thất bại
        """
        delay = self.measure(n_warmup=n_warmup, n_measure=n_measure)
        # Nghỉ ngắn giữa hai phép đo để traffic settle
        time.sleep(0.5)
        throughput = self.measure_throughput(duration=throughput_duration)
        return {
            'delay_ms'       : delay,
            'throughput_mbps': throughput,
        }

    def measure_path(self, path: list, flow_mgr,
                     n_warmup: int = None,
                     n_measure: int = None) -> float:
        """
        All-in-one: clear → install flow → ép route → đo delay.

        Giữ nguyên để backward compatible với code cũ.
        Code mới nên dùng eval.py loop trực tiếp vì nó
        cần force_path_routes() từ session.

        Returns:
            median one-way delay (ms), -1.0 nếu thất bại
        """
        path_str = ' → '.join(path)
        print(f'\n  Measuring path: {path_str}')

        flow_mgr.clear()
        time.sleep(0.8)

        ok = flow_mgr.install_and_wait(path)
        if not ok:
            print(f'  [Measurer] ✗ Flow không active')
            return -1.0

        route_ok = self.session.force_path_routes(path)
        if not route_ok:
            print(f'  [Measurer] ✗ force_path_routes thất bại')

        time.sleep(0.1)
        return self.measure(n_warmup, n_measure)

    # ── Private ──────────────────────────────────────────────────

    @staticmethod
    def _parse_rtt(output: str) -> float:
        """Parse 'time=X.XX ms' từ ping output → one-way = RTT/2."""
        m = re.search(r'time=([\d.]+)\s*ms', output)
        if m:
            return round(float(m.group(1)) / 2.0, 3)
        return -1.0