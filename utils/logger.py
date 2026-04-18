# utils/logger.py
"""
Shared logger cho toàn bộ project DQN Routing.

Cách dùng ở BẤT KỲ file nào:
    from utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Thông tin gì đó")

Tất cả log sẽ tự động ghi vào:
  - Terminal (stdout)
  - File: logs/training/<tên_file_log> (do train.py set up)
"""

import logging

# Tên logger gốc — tất cả child loggers đều kế thừa handlers từ đây
ROOT_LOGGER_NAME = 'dqn_routing'


def get_logger(name: str) -> logging.Logger:
    """
    Trả về logger con với tên module.

    Ví dụ:
        training/evaluate.py   → logger tên 'dqn_routing.training.evaluate'
        training/train.py      → logger tên 'dqn_routing.training.train'

    Tại sao dùng child logger?
    Python logging dùng hierarchy: child tự động propagate log
    lên root 'dqn_routing'. Root có handlers (file + console)
    → tất cả child đều được log mà không cần config lại.
    """
    return logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')


def setup_logger(log_filepath: str) -> logging.Logger:
    """
    Khởi tạo root logger với FileHandler + StreamHandler.

    Gọi MỘT LẦN DUY NHẤT ở đầu train.py.
    Sau đó tất cả file khác chỉ cần get_logger(__name__).

    Args:
        log_filepath: đường dẫn file log, ví dụ 'logs/training/train_random_20260329.log'

    Returns:
        root logger đã được cấu hình
    """
    import os
    os.makedirs(os.path.dirname(log_filepath), exist_ok=True)

    root_logger = logging.getLogger(ROOT_LOGGER_NAME)
    root_logger.setLevel(logging.INFO)

    # Xóa handlers cũ nếu có (tránh duplicate khi gọi lại)
    if root_logger.handlers:
        root_logger.handlers.clear()

    formatter = logging.Formatter('%(message)s')

    # Handler 1: ghi ra file
    fh = logging.FileHandler(log_filepath, encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    root_logger.addHandler(fh)

    # Handler 2: ghi ra terminal
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    root_logger.addHandler(ch)

    # Không propagate lên root logger của Python
    # (tránh log bị in 2 lần nếu root logger cũng có handlers)
    root_logger.propagate = False

    return root_logger