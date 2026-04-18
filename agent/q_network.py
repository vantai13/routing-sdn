# agent/q_network.py

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Dueling DQN Network — xấp xỉ Q(s, a) bằng cách phân rã thành:
        Q(s, a) = V(s) + A(s, a) - mean_a'[A(s, a')]

    V(s)    = giá trị của state s (không phụ thuộc action)
    A(s, a) = lợi thế của action a so với action trung bình tại s

    Tại sao phân rã có ích?
    Trong nhiều state của routing, câu hỏi "state này tốt hay xấu?"
    quan trọng hơn "action nào cụ thể tốt hơn?".
    Ví dụ: khi mạng tắc nghẽn toàn bộ, V(s) thấp cho mọi action —
    network không cần học riêng "R1 xấu" và "R2 xấu" mà chỉ cần học
    "state này xấu" một lần duy nhất.

    Kiến trúc:
        Input → Trunk (shared layers) → fork →  Value head (→ 1)
                                              └→ Advantage head (→ n_actions)
        Sau đó combine: Q = V + (A - mean(A))

    QUAN TRỌNG: Output shape GIỐNG HỆT DQN cũ → DQNAgent không cần sửa.
    """

    def __init__(self, state_size: int, action_size: int,
                 hidden_layers: list = None):
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [128, 64]

        self.action_size = action_size

        # THÊM: LayerNorm ở đầu để normalize input state
        # Tại sao LayerNorm thay vì BatchNorm?
        # BatchNorm cần batch_size > 1 và hoạt động tệ với RL
        # (mỗi step là 1 sample, không phải batch đồng nhất)
        # LayerNorm normalize theo feature dimension → ổn định hơn
        self.input_norm = nn.LayerNorm(state_size)

        # ── Trunk: tất cả hidden layers NGOẠI TRỪ layer cuối ──
        # Logic: layer cuối (64 units) sẽ được chia sẻ rồi fork ra 2 heads.
        # Nếu hidden_layers = [256, 128, 64], trunk dùng [256, 128].
        # Nếu hidden_layers = [128, 64], trunk dùng [128].
        # Layer cuối (64) sẽ được xây dựng thành trunk_out_size → heads.
        #
        # Tại sao không fork ngay sau tất cả layers?
        # Vì trunk cần đủ "sâu" để extract feature chung.
        # Fork quá sớm → hai heads phải học feature từ đầu → lãng phí.
        # Fork ở layer cuối của trunk → hai heads chỉ cần học
        # cách "đọc" feature đã được extract.

        trunk_layers = []
        in_size = state_size
        for h_size in hidden_layers:
            trunk_layers.append(nn.Linear(in_size, h_size))
            trunk_layers.append(nn.LayerNorm(h_size))  # THÊM sau mỗi Linear
            trunk_layers.append(nn.ReLU())
            in_size = h_size

        # in_size bây giờ = hidden_layers[-1] = kích thước output của trunk
        # Ví dụ: hidden_layers=[256,128,64] → trunk_out = 64
        self.trunk = nn.Sequential(*trunk_layers)
        trunk_out_size = in_size  # = hidden_layers[-1]

        # ── Value head: 1 số duy nhất ──
        # V(s) = "state này tốt bao nhiêu?"
        # Không phụ thuộc vào action cụ thể nào.
        # Thêm 1 hidden layer (trunk_out//2) để head có đủ capacity học.
        self.value_head = nn.Sequential(
            nn.Linear(trunk_out_size, trunk_out_size // 2),
            nn.ReLU(),
            nn.Linear(trunk_out_size // 2, 1)
            # Không có activation → V(s) là số thực bất kỳ
        )

        # ── Advantage head: n_actions số ──
        # A(s, a) = "action a tốt hơn/tệ hơn action trung bình bao nhiêu?"
        # Cùng cấu trúc với value head để cân bằng capacity.
        self.advantage_head = nn.Sequential(
            nn.Linear(trunk_out_size, trunk_out_size // 2),
            nn.ReLU(),
            nn.Linear(trunk_out_size // 2, action_size)
            # Không có activation → A(s,a) là số thực bất kỳ
        )

        # Khởi tạo weight theo He initialization
        self._init_weights()

    def _init_weights(self):
        """Khởi tạo weight theo He (Kaiming) — tốt nhất cho ReLU."""
        # Duyệt qua TẤT CẢ submodules: trunk, value_head, advantage_head
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: state → Q-values qua Dueling architecture.

        Args:
            x: tensor shape (batch_size, state_size) hoặc (state_size,)

        Returns:
            tensor shape (batch_size, action_size) — Q-value cho mọi action

        Tại sao trừ A.mean()?
        Không có ràng buộc nào ngăn network học:
            V(s) = 100, A(s, R1) = -95, A(s, R2) = -93
        hay:
            V(s) = 5,   A(s, R1) = 0,   A(s, R2) = 2
        Cả hai cho Q(s,R2) = 7, nhưng V và A hoàn toàn khác nhau.
        Hệ thống "không xác định" (unidentifiable) → network không biết
        nên học theo cách nào → training bất ổn định.

        Fix: ép A.mean() = 0 bằng cách trừ đi.
        Kết quả: V(s) = "giá trị trung bình thực sự của state",
                 A(s,a) = "chênh lệch so với trung bình" (có thể âm).
        Bây giờ chỉ có một cách duy nhất để biểu diễn mỗi Q → ổn định.
        """
        x = self.input_norm(x)
        # Bước 1: Chạy qua trunk để extract shared features
        features = self.trunk(x)   # shape: (batch, trunk_out_size)

        # Bước 2: Chạy qua 2 heads SONG SONG (không phụ thuộc nhau)
        V = self.value_head(features)       # shape: (batch, 1)
        A = self.advantage_head(features)   # shape: (batch, n_actions)

        # Bước 3: Combine
        # A.mean(dim=1, keepdim=True) → shape: (batch, 1)
        # Giữ keepdim=True để broadcast được với A shape (batch, n_actions)
        # Nếu không có keepdim → shape (batch,) → broadcast sai!
        Q = V + (A - A.mean(dim=1, keepdim=True))
        # Q shape: (batch, n_actions) ← GIỐNG HỆT DQN cũ

        return Q

    def get_action_values(self, state_np: 'np.ndarray',
                          device: torch.device) -> torch.Tensor:
        """
        Helper: nhận numpy array, trả về Q-values (không tính gradient).
        KHÔNG thay đổi so với DQN cũ — interface giữ nguyên.
        """
        import numpy as np
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state_np).unsqueeze(0).to(device)
            return self.forward(state_tensor).squeeze(0)
        
