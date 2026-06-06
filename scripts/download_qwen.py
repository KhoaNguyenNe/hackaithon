"""Tải Qwen3.5 về thư mục local trước khi chạy Docker/inference."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    """Tải snapshot model từ Hugging Face.

    Input:
        MODEL_ID: Tên model Hugging Face, mặc định Qwen/Qwen3.5-2B.
        MODEL_PATH: Thư mục lưu local, mặc định models/qwen3.5-2b.
        HF_TOKEN: Token Hugging Face nếu model hoặc mạng yêu cầu.

    Output:
        Thư mục model đầy đủ file config/tokenizer/weights.

    Logic chính:
        Việc tải model diễn ra trước inference. Khi chạy app.main, code chỉ load
        từ MODEL_PATH với local_files_only=True nên không phụ thuộc internet.
    """
    project_root = Path(__file__).resolve().parents[1]
    model_id = os.getenv("MODEL_ID", "Qwen/Qwen3.5-2B")
    model_path = Path(os.getenv("MODEL_PATH", project_root / "models" / "qwen3.5-2b"))
    if not model_path.is_absolute():
        model_path = project_root / model_path

    token = os.getenv("HF_TOKEN") or None
    print(f"Đang tải {model_id} về {model_path} ...", flush=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=model_path,
        local_dir_use_symlinks=False,
        token=token,
    )
    print("Hoàn tất tải model.", flush=True)


if __name__ == "__main__":
    main()
