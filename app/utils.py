"""Các tiện ích nhỏ dùng chung trong pipeline inference."""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def ensure_dir(path: Path) -> None:
    """Tạo thư mục cha nếu chưa tồn tại.

    Input:
        path: Đường dẫn file hoặc thư mục cần đảm bảo tồn tại.

    Output:
        Không trả về giá trị.

    Logic chính:
        Nếu path có suffix thì coi đây là file và tạo parent. Nếu không có suffix
        thì coi đây là thư mục cần tạo trực tiếp.
    """
    target = path.parent if path.suffix else path
    target.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    """In log ngắn gọn kèm thời gian.

    Input:
        message: Nội dung cần ghi log.

    Output:
        Không trả về giá trị, chỉ in ra stdout.

    Logic chính:
        Hàm giữ format log thống nhất để dễ đọc khi chạy Docker hoặc local.
    """
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


@contextmanager
def timer() -> Iterator[callable]:
    """Đo thời gian chạy cho một khối lệnh.

    Input:
        Không có input trực tiếp; dùng bằng cú pháp with timer() as elapsed.

    Output:
        Một hàm elapsed() trả về số giây đã trôi qua.

    Logic chính:
        Ghi lại thời điểm bắt đầu bằng perf_counter. Hàm elapsed đọc lại thời gian
        hiện tại để main.py có thể log tổng thời gian xử lý.
    """
    start = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - start

    yield elapsed


def safe_text(value: object) -> str:
    """Chuẩn hóa giá trị bất kỳ thành chuỗi an toàn.

    Input:
        value: Dữ liệu có thể là chuỗi, số, NaN hoặc None.

    Output:
        Chuỗi đã strip, không trả về 'nan' cho dữ liệu thiếu.

    Logic chính:
        Hàm kiểm tra None và NaN bằng tính chất NaN != NaN. Các giá trị hợp lệ
        được ép sang str rồi loại bỏ khoảng trắng thừa ở hai đầu.
    """
    if value is None:
        return ""
    try:
        if value != value:
            return ""
    except Exception:
        pass
    return str(value).strip()

