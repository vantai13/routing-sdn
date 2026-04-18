class Topology:

    def __init__(self, config: dict):
        topo_cfg = config['topology']

        self.nodes = topo_cfg['nodes']
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        self.n_nodes = len(self.nodes)

        self.source = topo_cfg['source']
        self.destination = topo_cfg['destination']

        self.adjacency = {node: [] for node in self.nodes}
        self.link_info = {}

        for edge in topo_cfg['edges']:
            src, dst, delay, bw = edge
            # Thêm cả hai chiều nếu muốn bidirectional
            # Hiện tại giữ directed graph như cũ
            self.adjacency[src].append(dst)
            self.link_info[(src, dst)] = {
                'base_delay': delay,
                'base_bw':    bw
            }

        # THÊM MỚI: Validate để phát hiện lỗi config sớm
        self._validate()

    def _validate(self):
        """
        Kiểm tra topology hợp lệ.
        Chạy lúc khởi tạo → phát hiện lỗi config ngay,
        không phải lúc training (sẽ rất khó debug).
        """
        assert self.source in self.nodes, \
            f"Source '{self.source}' không có trong danh sách nodes!"
        assert self.destination in self.nodes, \
            f"Destination '{self.destination}' không có trong danh sách nodes!"

        # Kiểm tra source có neighbor không
        assert len(self.adjacency[self.source]) > 0, \
            f"Source '{self.source}' không có neighbor nào!"

        # Kiểm tra có đường từ source đến destination không (BFS đơn giản)
        visited = set()
        queue = [self.source]
        while queue:
            node = queue.pop(0)
            if node == self.destination:
                return  # Tìm thấy đường, OK
            if node in visited:
                continue
            visited.add(node)
            queue.extend(self.adjacency[node])

        raise ValueError(
            f"Không có đường nào từ '{self.source}' đến '{self.destination}'!"
            f" Kiểm tra lại file config."
        )

    def get_neighbors(self, node: str) -> list:
        return self.adjacency[node]

    def get_neighbor_indices(self, node: str) -> list:
        return [self.node_to_idx[n] for n in self.adjacency[node]]

    def get_all_links(self) -> list:
        return list(self.link_info.keys())

    def node_idx(self, node: str) -> int:
        return self.node_to_idx[node]

    def idx_to_node(self, idx: int) -> str:
        return self.nodes[idx]

    def get_all_paths(self, src: str = None, dst: str = None,
                      max_depth: int = 10) -> list:
        """
        Tìm tất cả đường từ src đến dst (dùng để debug và visualize).
        Không dùng trong training — chỉ dùng để kiểm tra topology.
        """
        if src is None:
            src = self.source
        if dst is None:
            dst = self.destination

        all_paths = []

        def dfs(current, path, visited):
            if len(path) > max_depth:
                return
            if current == dst:
                all_paths.append(list(path))
                return
            for neighbor in self.adjacency.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    path.append(neighbor)
                    dfs(neighbor, path, visited)
                    path.pop()
                    visited.remove(neighbor)

        dfs(src, [src], {src})
        return all_paths