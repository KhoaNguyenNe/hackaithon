"""Cấu hình tập trung cho toàn bộ dự án AI Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_ANSWERS = ("A", "B", "C", "D")
DEFAULT_LOCAL_MODEL_DIRS = (
    PROJECT_ROOT / "models" / "qwen3.5-2b",
)


def _load_env_file(path: Path) -> None:
    """Nạp biến môi trường từ file .env nếu file tồn tại.

    Input:
        path: Đường dẫn tới file .env.

    Output:
        Không trả về giá trị; cập nhật os.environ cho các biến chưa có.

    Logic chính:
        Python không tự đọc .env. Hàm này đọc từng dòng KEY=VALUE, bỏ comment và
        dòng trống, hỗ trợ value có dấu nháy. Biến đã tồn tại trong terminal được
        giữ nguyên để người dùng vẫn override cấu hình khi cần.
    """
    if not path.exists() or not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_env_files() -> None:
    """Nạp các file môi trường mặc định của project.

    Input:
        Không có input trực tiếp.

    Output:
        Không trả về giá trị.

    Logic chính:
        Hàm ưu tiên .env vì đây là file người dùng thật sự chỉnh. Nếu thiếu .env,
        hàm đọc .env.qwen.example để project demo vẫn có cấu hình mẫu.
    """
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        _load_env_file(env_path)
        return
    _load_env_file(PROJECT_ROOT / ".env.qwen.example")


def _env_int(name: str, default: int) -> int:
    """Đọc biến môi trường dạng số nguyên và trả về giá trị mặc định nếu lỗi.

    Input:
        name: Tên biến môi trường cần đọc.
        default: Giá trị dùng khi biến môi trường không tồn tại hoặc không hợp lệ.

    Output:
        Một số nguyên an toàn.

    Logic chính:
        Hàm cố gắng ép kiểu chuỗi từ biến môi trường sang int. Nếu thất bại,
        hàm không làm chương trình crash mà trả về default.
    """
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _default_output_path() -> Path:
    """Chọn đường dẫn output phù hợp cho Docker hoặc chạy local.

    Input:
        Không có input trực tiếp; hàm quan sát thư mục hiện có trên máy chạy.

    Output:
        Đường dẫn file pred.csv.

    Logic chính:
        Trong Docker của cuộc thi thường có thư mục /output. Khi chạy local trên
        Windows/Linux và chưa có /output, hàm dùng output/pred.csv trong project.
    """
    docker_output_dir = Path("/output")
    docker_input_files = (Path("/data/private_test.csv"), Path("/data/public_test.csv"))
    if Path("/.dockerenv").exists() or any(path.exists() for path in docker_input_files):
        return docker_output_dir / "pred.csv"
    return PROJECT_ROOT / "output" / "pred.csv"


def _default_model_path() -> str:
    """Tự tìm model local nếu người dùng chưa set MODEL_PATH.

    Input:
        Không có input trực tiếp; hàm kiểm tra các thư mục model mặc định.

    Output:
        Chuỗi đường dẫn model nếu tìm thấy, ngược lại là chuỗi rỗng.

    Logic chính:
        Ưu tiên thư mục Qwen3.5 đã tải trong project. Chỉ nhận thư mục có
        config.json để tránh nhầm README hoặc thư mục rỗng là model hợp lệ.
    """
    model_env = os.getenv("MODEL_PATH", "").strip()
    if model_env:
        model_path = Path(model_env)
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        return str(model_path)

    for model_dir in DEFAULT_LOCAL_MODEL_DIRS:
        if model_dir.exists() and (model_dir / "config.json").exists():
            return str(model_dir)
    return ""


@dataclass(frozen=True)
class AppConfig:
    """Đối tượng gom cấu hình inference của agent.

    Input:
        Các trường cấu hình được truyền khi khởi tạo hoặc lấy từ biến môi trường.

    Output:
        Một object bất biến để các module dùng chung.

    Logic chính:
        Class chỉ lưu cấu hình, không tự chạy inference. Cách này giúp thay model,
        batch size hoặc đường dẫn input/output mà không cần sửa code logic.
    """

    input_candidates: List[Path]
    output_path: Path
    model_path: str
    batch_size: int
    device: str
    max_input_tokens: int
    enable_llm: bool
    use_chat_template: bool
    disable_thinking: bool

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Tạo cấu hình từ biến môi trường.

        Input:
            Các biến môi trường như INPUT_PATH, OUTPUT_PATH, MODEL_PATH,
            BATCH_SIZE, DEVICE, MAX_INPUT_TOKENS.

        Output:
            Một AppConfig đã có đủ đường dẫn và tham số chạy.

        Logic chính:
            Hàm ưu tiên INPUT_PATH nếu người dùng chỉ định. Nếu không, input được
            tìm theo thứ tự của cuộc thi: private test, public test, sample local.
        """
        load_env_files()

        input_path = os.getenv("INPUT_PATH", "").strip()
        if input_path:
            input_candidates = [Path(input_path)]
        else:
            input_candidates = [
                Path("/data/private_test.csv"),
                Path("/data/public_test.csv"),
                PROJECT_ROOT / "data" / "sample_test.csv",
            ]

        output_env = os.getenv("OUTPUT_PATH", "").strip()
        if output_env:
            output_path = Path(output_env)
            if not output_path.is_absolute():
                output_path = PROJECT_ROOT / output_path
        else:
            output_path = _default_output_path()

        return cls(
            input_candidates=input_candidates,
            output_path=output_path,
            model_path=_default_model_path(),
            batch_size=_env_int("BATCH_SIZE", 4),
            device=os.getenv("DEVICE", "auto").strip() or "auto",
            max_input_tokens=_env_int("MAX_INPUT_TOKENS", 768),
            enable_llm=os.getenv("ENABLE_LLM", "1").strip().lower() not in {"0", "false", "no"},
            use_chat_template=os.getenv("USE_CHAT_TEMPLATE", "1").strip().lower()
            not in {"0", "false", "no"},
            disable_thinking=os.getenv("DISABLE_THINKING", "1").strip().lower()
            not in {"0", "false", "no"},
        )
