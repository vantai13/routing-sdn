# env/failure_env.py
# Kế thừa SDNRoutingEnv, thêm khả năng inject link failure GIỮA episode

import numpy as np
from env.sdn_env import SDNRoutingEnv


class LinkFailureEnv(SDNRoutingEnv):
    """
    Môi trường có thể "bẻ gãy" một link ở bất kỳ step nào.

    TẠI SAO kế thừa thay vì viết mới?
    - SDNRoutingEnv đã xử lý tốt observation, reward, action mask
    - Chúng ta chỉ cần thêm 1 tính năng: inject_failure(step)
    - Kế thừa = tái sử dụng 200 dòng code, chỉ override step()
    - Các test cũ vẫn chạy bình thường với SDNRoutingEnv gốc

    Cách dùng:
        env = LinkFailureEnv(cfg, scenario='normal', failure_step=5)
        # Tại step thứ 5, link R1→DST sẽ tự động bị down
    """

    def __init__(self, config: dict, scenario: str = 'normal',
                 failure_step: int = 5,
                 failed_link: tuple = ('E1', 'C1')):
        """
        Args:
            config      : config dict từ default.yaml
            scenario    : kịch bản ban đầu trước khi failure
            failure_step: step thứ mấy thì inject failure
                         (đếm từ 0, mặc định step 5)
            failed_link : tuple (src, dst) của link sẽ bị down
                         Mặc định ('E1', 'C1') — thú vị nhất
                         vì buộc agent phải chuyển sang R2
        """
        super().__init__(config, scenario)
        self.failure_step  = failure_step
        self.failed_link   = failed_link
        self.failure_active = False   # flag: failure đã xảy ra chưa

        # Lưu delay "giả lập failure" — gán delay cực lớn thay vì
        # xóa link khỏi topology (đơn giản hơn, không cần sửa Topology class)
        self.FAILURE_DELAY = 9999.0   # ms — thực chất = unreachable

    def reset(self, **kwargs):
        """Reset lại cả failure state cùng với env."""
        obs, info = super().reset(**kwargs)
        self.failure_active = False
        # step_count đã được reset bởi super().reset() về 0
        return obs, info

    def step(self, action: int):
        """
        Override step() để inject failure đúng lúc.

        Logic:
        1. Kiểm tra: đã đến failure_step chưa?
        2. Nếu đến rồi → gọi _inject_link_failure() một lần
        3. Gọi super().step() như bình thường
           (observation sẽ tự động phản ánh link bị down
            vì _get_observation() đọc từ simulator)

        TẠI SAO inject TRƯỚC khi gọi super().step()?
        Vì super().step() gọi _get_observation() bên trong.
        Nếu inject sau, observation của step này vẫn thấy
        link "bình thường" — agent không biết failure đã xảy ra.
        Inject trước → observation phản ánh reality ngay lập tức.
        """
        # Inject failure đúng một lần tại failure_step
        if self.step_count == self.failure_step and not self.failure_active:
            self._inject_link_failure()
            self.failure_active = True

        return super().step(action)

    def _inject_link_failure(self):
        """
        "Bẻ gãy" link bằng cách gán delay cực lớn.

        TẠI SAO dùng delay cực lớn thay vì xóa link?
        Phương án 1 — Xóa link khỏi topology:
            Phải sửa Topology class, get_neighbors(), action_mask...
            Nhiều chỗ cần sửa → dễ break.

        Phương án 2 — Gán delay = 9999ms (chúng ta dùng cái này):
            Chỉ sửa simulator.current_stats — không đụng topology
            Agent vẫn "thấy" link tồn tại trong action_mask,
            nhưng Q-value của nó sẽ rất thấp do delay cực lớn.
            Đây thực ra là mô hình thực tế hơn:
            một link bị degraded nặng ≈ link down.

        Sau failure, agent vẫn có thể chọn R1 (mask không đổi),
        nhưng Q(SRC→R1) sẽ rất thấp → agent tự chuyển sang R2.
        Đây chính là hành vi chúng ta muốn quan sát!
        """
        src, dst = self.failed_link
        if (src, dst) in self.simulator.current_stats:
            # Gán delay cực lớn — normalize ra observation sẽ = 1.0 (clipped)
            self.simulator.current_stats[(src, dst)]['delay'] = self.FAILURE_DELAY
            # Bandwidth cũng giảm về gần 0
            self.simulator.current_stats[(src, dst)]['bw'] = 0.1
            # Queue của node src tăng cao — link bị tắc
            self.simulator.queue_lengths[src] = 0.95
            print(f"  [FAILURE] Link {src}→{dst} bị down tại step {self.step_count}!")

    def get_failure_info(self) -> dict:
        """
        Trả về thông tin về trạng thái failure hiện tại.
        Dùng cho logging và visualization.
        """
        src, dst = self.failed_link
        return {
            'failure_active': self.failure_active,
            'failed_link'   : f'{src}→{dst}',
            'failure_step'  : self.failure_step,
            'current_delay' : self.simulator.current_stats.get(
                                (src, dst), {}).get('delay', 0)
        }