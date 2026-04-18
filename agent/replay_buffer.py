import random
import numpy as np
from collections import deque


class ReplayBuffer:
    """
    Bộ nhớ kinh nghiệm của Agent.

    Lưu trữ các "transition" — mỗi transition là một khoảnh khắc
    agent đã trải qua:
        s  = state lúc đó (mạng đang như thế nào)
        a  = action đã chọn (đi router nào)
        r  = reward nhận được (tốt hay xấu)
        s' = state sau đó (mạng thay đổi thế nào)
        done = episode có kết thúc không

    TẠI SAO cần class riêng thay vì dùng list thông thường?
    - deque(maxlen=N): tự động xóa phần tử cũ khi đầy — không cần quản lý thủ công
    - sample() trả về batch đã reshape sẵn để đưa thẳng vào PyTorch
    - Tách riêng để dễ test độc lập
    """

    def __init__(self, capacity: int = 50000):
        # deque với maxlen: khi buffer đầy (50000 phần tử),
        # thêm vào 1 thì phần tử cũ nhất tự động bị xóa.
        # Không cần if len > capacity: delete — deque tự làm.
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        Lưu một transition vào buffer.

        Gọi sau MỖI bước env.step() — tức là mỗi lần gói tin
        di chuyển một hop trong mạng.

        Args:
            state      : numpy array shape (16,) — state trước action
            action     : int — index của node đã chọn (0, 1, 2, hoặc 3)
            reward     : float — reward nhận từ env (-0.1, 100, -50...)
            next_state : numpy array shape (16,) — state sau action
            done       : bool — True nếu episode kết thúc
        """
        # Lưu dưới dạng tuple — nhỏ gọn, không tốn RAM như dict
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int = 64):
        """
        Lấy ngẫu nhiên batch_size transition để train.

        TẠI SAO ngẫu nhiên?
        Nếu lấy tuần tự (bước 1→2→3→4...), các mẫu liền nhau
        rất tương quan: "gói tin ở SRC, đi R1, đến R1, đi DST..."
        Khi train trên dữ liệu tương quan, network bị "overfit"
        vào pattern gần nhất và quên pattern cũ.

        Random sampling: trộn kinh nghiệm từ nhiều episode, nhiều
        scenario khác nhau → network học tổng quát hơn.

        Returns:
            Tuple 5 numpy arrays — đã stack sẵn theo batch dimension
        """
        # random.sample đảm bảo không lấy trùng trong cùng một batch
        batch = random.sample(self.buffer, batch_size)

        # zip(*batch) = "unzip" — tách list of tuples thành 5 lists riêng
        # Ví dụ: [(s1,a1,r1,s1',d1), (s2,a2,r2,s2',d2)] 
        #      → ([s1,s2], [a1,a2], [r1,r2], [s1',s2'], [d1,d2])
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            # Stack thành batch: list of (16,) → array (64, 16)
            np.array(states,      dtype=np.float32),
            # Actions là int, dùng int64 để index PyTorch tensor
            np.array(actions,     dtype=np.int64),
            # Rewards float thường
            np.array(rewards,     dtype=np.float32),
            # Next states giống states
            np.array(next_states, dtype=np.float32),
            # Done: float vì dùng trong phép nhân (1 - done)
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        """Cho phép dùng len(buffer) để kiểm tra buffer đủ lớn chưa."""
        return len(self.buffer)

    def is_ready(self, batch_size: int = 64) -> bool:
        """
        Buffer đủ dữ liệu để bắt đầu train chưa?

        TẠI SAO cần check này?
        Nếu buffer chỉ có 10 transition mà batch_size=64,
        random.sample sẽ raise ValueError.
        Thêm nữa: train quá sớm khi ít dữ liệu → overfit ngay từ đầu.
        Thường chờ buffer có ít nhất 1000 transition mới bắt đầu train.
        """
        return len(self.buffer) >= batch_size
    
class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer.

    Ý tưởng cốt lõi: sample nhiều hơn từ transition có TD error lớn.
    Transition có TD error lớn = network đang sai nhiều ở đó = học được nhiều.

    Cấu trúc dữ liệu: SUM TREE
    Tại sao dùng cây thay vì list?
    Nếu dùng list: mỗi lần sample phải tính Σ priority → O(N).
    SumTree: tìm transition theo priority trong O(log N).
    Với buffer 100k transitions, log(100k) ≈ 17 thao tác vs 100k.

    SumTree hoạt động thế nào?
    - Leaf nodes: priority của từng transition
    - Internal nodes: tổng priority của subtree
    - Root: tổng tất cả priority
    - Sample: random float r in [0, root_sum], đi từ root xuống leaf
    """

    def __init__(self, capacity: int = 100000,
                 alpha: float = 0.6,
                 beta_start: float = 0.4,
                 beta_end: float = 1.0,
                 beta_anneal_steps: int = 100000,
                 epsilon: float = 1e-6):
        """
        Args:
            capacity     : số lượng transition tối đa
            alpha        : mức độ ưu tiên (0=uniform, 1=full priority)
            beta_start   : IS weight ban đầu (nhỏ → ít hiệu chỉnh)
            beta_end     : IS weight cuối (1.0 → hiệu chỉnh đầy đủ)
            beta_anneal_steps: số bước để beta tăng từ start đến end
            epsilon      : nhỏ để priority không bao giờ = 0
        """
        self.capacity = capacity
        self.alpha    = alpha
        self.beta     = beta_start
        self.beta_end = beta_end
        self.beta_increment = (beta_end - beta_start) / beta_anneal_steps
        self.epsilon  = epsilon

        # SumTree: array có kích thước 2*capacity - 1
        # Index 0 đến capacity-2: internal nodes
        # Index capacity-1 đến 2*capacity-2: leaf nodes (chứa priority)
        self.tree     = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data     = [None] * capacity  # transitions
        self.size     = 0                  # số transition hiện có
        self.ptr      = 0                  # vị trí ghi tiếp theo (circular)

        # Max priority để khởi tạo priority cho transition mới
        # Tại sao dùng max?
        # Transition mới chưa có TD error → gán priority cao nhất
        # → đảm bảo nó được sample ít nhất một lần để tính TD error thực
        self.max_priority = 1.0

    def _tree_update(self, leaf_idx: int, priority: float):
        """
        Cập nhật priority của một leaf và propagate lên root.

        leaf_idx: vị trí trong data array (0 to capacity-1)
        priority: giá trị mới

        Tree index của leaf = leaf_idx + capacity - 1
        """
        tree_idx = leaf_idx + self.capacity - 1
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority

        # Đi từ leaf lên root, cập nhật tổng
        # parent(i) = (i - 1) // 2
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def push(self, state, action, reward, next_state, done):
        """
        Lưu transition với priority = max_priority^alpha.
        Transition mới luôn được gán priority cao nhất.
        """
        # Tính priority: max_priority^alpha
        # Tại sao ^alpha? Để smooth hóa sự chênh lệch giữa priorities.
        # alpha=0.6: priorities bớt extreme hơn so với alpha=1.0
        priority = self.max_priority ** self.alpha

        # Ghi data
        self.data[self.ptr] = (state, action, reward, next_state, done)

        # Cập nhật tree
        self._tree_update(self.ptr, priority)

        # Circular buffer
        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _get_leaf(self, value: float):
        """
        Tìm leaf node có priority tích lũy >= value.

        Đây là core của SumTree sampling:
        - Đi từ root (idx=0) xuống leaf
        - Mỗi bước: nếu left_child_sum >= value → đi trái
                    ngược lại → value -= left_child_sum → đi phải

        Returns: (tree_idx, leaf_priority, data_idx)
        """
        idx = 0  # bắt đầu từ root
        while idx < self.capacity - 1:   # khi chưa đến leaf
            left  = 2 * idx + 1
            right = 2 * idx + 2
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right

        data_idx = idx - (self.capacity - 1)
        return idx, self.tree[idx], data_idx

    def sample(self, batch_size: int):
        """
        Sample batch_size transitions theo priority.

        Chia [0, total_priority] thành batch_size đoạn bằng nhau.
        Trong mỗi đoạn, sample ngẫu nhiên 1 điểm.
        → Stratified sampling: đảm bảo sample đều hơn, tránh cluster.

        Returns:
            states, actions, rewards, next_states, dones,
            weights (IS weights), indices (để update priority sau)
        """
        assert self.size >= batch_size, \
            f"Buffer có {self.size} transitions, cần {batch_size}"

        indices      = np.empty(batch_size, dtype=np.int32)
        is_weights   = np.empty(batch_size, dtype=np.float32)
        batch_data   = []

        total = self.tree[0]   # root = tổng tất cả priority
        segment = total / batch_size

        # Anneal beta theo thời gian
        self.beta = min(self.beta_end, self.beta + self.beta_increment)

        # Min priority để tính max IS weight
        # IS weight = (N * P(i))^(-beta)
        # Max IS weight ứng với min P(i) (transition ít được ưu tiên nhất)
        # Normalize IS weight bằng max → tất cả weight ≤ 1
        min_prob = np.min(self.tree[self.capacity-1:self.capacity-1+self.size]) / total
        # Tránh chia cho 0
        if min_prob == 0:
            min_prob = 1e-8
        max_weight = (self.size * min_prob) ** (-self.beta)

        for i in range(batch_size):
            # Sample 1 giá trị trong đoạn [segment*i, segment*(i+1)]
            a = segment * i
            b = segment * (i + 1)
            value = np.random.uniform(a, b)

            tree_idx, priority, data_idx = self._get_leaf(value)

            # Tính IS weight
            prob = priority / total
            if prob == 0:
                prob = 1e-8
            weight = (self.size * prob) ** (-self.beta)
            # Normalize bằng max_weight
            is_weights[i] = weight / max_weight

            indices[i] = data_idx
            batch_data.append(self.data[data_idx])

        # Unzip batch
        states, actions, rewards, next_states, dones = zip(*batch_data)

        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
            is_weights,   # shape (batch_size,) — IS correction weights
            indices,      # shape (batch_size,) — để update priority
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """
        Cập nhật priority sau khi tính TD error.
        Gọi sau mỗi train_step().

        Args:
            indices  : indices từ sample() call
            td_errors: TD errors tương ứng, shape (batch_size,)
        """
        for idx, error in zip(indices, td_errors):
            # priority = (|TD_error| + epsilon)^alpha
            # +epsilon: tránh priority = 0 (transition không bao giờ bị bỏ qua)
            priority = (abs(error) + self.epsilon) ** self.alpha
            self._tree_update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return self.size

    def is_ready(self, batch_size: int) -> bool:
        return self.size >= batch_size