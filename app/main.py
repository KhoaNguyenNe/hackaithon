"""Entry point chính để chạy inference và tạo /output/pred.csv."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from app.agent import AIAgent
from app.config import AppConfig, PROJECT_ROOT
from app.data_loader import load_samples, save_predictions
from app.evaluate import evaluate
from app.utils import log, timer


def find_input_file(candidates: List[Path]) -> Path:
    """Tìm file input theo thứ tự ưu tiên.

    Input:
        candidates: Danh sách đường dẫn có thể chứa test CSV.

    Output:
        Đường dẫn đầu tiên tồn tại.

    Logic chính:
        Cuộc thi dùng /data/private_test.csv hoặc /data/public_test.csv. Khi chạy
        local, project có data/sample_test.csv. Nếu không có file nào, hàm raise
        FileNotFoundError với thông báo rõ ràng.
    """
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    joined = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Không tìm thấy input CSV. Đã thử: {joined}")


def build_predictions(samples: List[dict], agent: AIAgent) -> List[dict]:
    """Chạy agent và ghép question_id với đáp án.

    Input:
        samples: Danh sách câu hỏi đã chuẩn hóa.
        agent: AIAgent đã khởi tạo.

    Output:
        Danh sách dict gồm đúng hai khóa question_id và answer.

    Logic chính:
        Agent trả về danh sách answer cùng thứ tự input. Hàm này ghép lại với
        question_id để chuẩn bị ghi CSV đúng format.
    """
    answers = agent.predict_batch(samples)
    return [
        {
            "question_id": sample.get("question_id") or sample.get("qid", str(index + 1)),
            "answer": answer,
        }
        for index, (sample, answer) in enumerate(zip(samples, answers))
    ]


def  (input_path: Path) -> Optional[Path]:
    """Tìm file đáp án thật để đánh giá local nếu có.

    Input:
        input_path: File test đang được dùng cho inference.

    Output:
        Path tới file truth nếu tìm thấy, ngược lại None.

    Logic chính:
        Chỉ dùng TRUTH_PATH khi người dùng chủ động cấu hình. Runtime private/
        public không có nhãn nên hàm mặc định trả về None và không ảnh hưởng
        pred.csv.
    """
    truth_env = os.getenv("TRUTH_PATH", "").strip()
    if truth_env:
        truth_path = Path(truth_env)
        return truth_path if truth_path.exists() else None
    
    ###### CODE ĐỂ SO SÁNH CÂU TRẢ LỜI CỦA AI VS ĐÁP ÁN
    sample_input = PROJECT_ROOT / "data" / "sample_test.csv"
    sample_truth = PROJECT_ROOT / "data" / "sample_truth.csv"
    if input_path.resolve() == sample_input.resolve() and sample_truth.exists():
        return sample_truth
    
    return None


def log_evaluation_if_available(input_path: Path, pred_path: Path) -> None:
    """In số câu đúng/tổng số câu nếu có file đáp án thật.

    Input:
        input_path: File input đã chạy inference.
        pred_path: File pred.csv vừa ghi.

    Output:
        Không trả về giá trị; chỉ log metrics và ghi output/metrics.json.

    Logic chính:
        Hàm cố gắng tìm truth file rồi gọi evaluate(). Nếu không có truth hoặc
        file truth lỗi, chương trình chỉ log cảnh báo nhẹ và vẫn giữ pred.csv.
    """
    truth_path = find_truth_file(input_path)
    if not truth_path:
        log("Không có file đáp án thật nên bỏ qua bước tính correct/total.")
        return

    try:
        metrics_path = PROJECT_ROOT / "output" / "metrics.json"
        metrics = evaluate(pred_path, truth_path, metrics_path)
        log(
            "Kết quả đúng của mô hình: "
            f"{metrics['correct']}/{metrics['total']} "
            f"(accuracy={metrics['accuracy']:.4f})"
        )
    except Exception as exc:
        log(f"Không đánh giá được pred.csv bằng truth file: {exc}")


def main() -> None:
    """Chạy toàn bộ pipeline inference.

    Input:
        File CSV được tìm tự động hoặc lấy từ INPUT_PATH.

    Output:
        File pred.csv gồm hai cột question_id và answer.

    Logic chính:
        Tìm input, đọc và chuẩn hóa dữ liệu, khởi tạo agent, dự đoán từng câu,
        ghi output và log số lượng câu cùng thời gian chạy.
    """
    config = AppConfig.from_env()
    with timer() as elapsed:
        input_path = find_input_file(config.input_candidates)
        log(f"Input: {input_path}")

        samples = load_samples(input_path)
        log(f"Đã đọc {len(samples)} câu hỏi.")

        agent = AIAgent(config)
        predictions = build_predictions(samples, agent)
        save_predictions(predictions, config.output_path)

        answered_count = len(predictions)
        log(f"Đã trả lời {answered_count}/{len(samples)} câu.")
        log(f"Output: {config.output_path}")
        log_evaluation_if_available(input_path, config.output_path)
        log(f"Thời gian chạy: {elapsed():.2f} giây.")


if __name__ == "__main__":
    main()
