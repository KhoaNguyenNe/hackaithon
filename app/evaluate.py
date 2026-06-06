"""Script đánh giá pred.csv khi có file nhãn thật."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd

from app.config import PROJECT_ROOT, VALID_ANSWERS
from app.data_loader import ID_CANDIDATES, _canonical_name
from app.utils import ensure_dir, log, safe_text


ANSWER_COLUMNS = ("answer", "label", "correct_answer", "correct", "gold", "target")


def _find_id_column(df: pd.DataFrame) -> Optional[str]:
    """Tìm cột định danh câu hỏi trong pred/truth.

    Input:
        df: DataFrame dự đoán hoặc nhãn thật.

    Output:
        Tên cột ID nếu có, ngược lại None.

    Logic chính:
        Đề yêu cầu output dùng question_id, nhưng sample cũ có thể dùng qid.
        Hàm này chấp nhận cả hai để đánh giá local không phụ thuộc tên cột.
    """
    column_map = {_canonical_name(column): str(column) for column in df.columns}
    for candidate in ID_CANDIDATES:
        column = column_map.get(_canonical_name(candidate))
        if column:
            return column
    return None


def _find_answer_column(df: pd.DataFrame) -> Optional[str]:
    """Tìm cột đáp án trong file nhãn.

    Input:
        df: DataFrame nhãn thật.

    Output:
        Tên cột đáp án nếu có, ngược lại None.

    Logic chính:
        Cuộc thi hoặc file tự tạo có thể gọi cột đáp án là answer, label hoặc
        correct_answer. Hàm chuẩn hóa tên cột rồi so với danh sách ứng viên.
    """
    column_map = {_canonical_name(column): str(column) for column in df.columns}
    for candidate in ANSWER_COLUMNS:
        column = column_map.get(_canonical_name(candidate))
        if column:
            return column
    return None


def evaluate(pred_path: Path, truth_path: Path, metrics_path: Optional[Path] = None) -> dict:
    """Đếm số câu đúng và tính accuracy.

    Input:
        pred_path: File dự đoán có cột question_id, answer.
        truth_path: File nhãn thật có question_id/qid và một cột đáp án.
        metrics_path: File JSON tùy chọn để lưu metrics.

    Output:
        Dict metrics gồm total, correct, accuracy, invalid_predictions, missing_predictions.

    Logic chính:
        Hàm merge pred và truth theo question_id, chuẩn hóa answer về chữ hoa,
        đếm số dòng đúng, dòng thiếu dự đoán và dòng có đáp án không thuộc A/B/C/D.
    """
    pred_df = pd.read_csv(pred_path, dtype=str).fillna("")
    truth_df = pd.read_csv(truth_path, dtype=str).fillna("")

    pred_id_col = _find_id_column(pred_df)
    truth_id_col = _find_id_column(truth_df)
    if not pred_id_col or not truth_id_col:
        raise ValueError("Cả pred và truth đều cần có cột question_id hoặc qid.")
    if "answer" not in pred_df.columns:
        raise ValueError("File pred cần có cột answer.")

    truth_answer_col = _find_answer_column(truth_df)
    if not truth_answer_col:
        raise ValueError(f"Không tìm thấy cột đáp án trong truth. Hỗ trợ: {ANSWER_COLUMNS}")

    pred_df = (
        pred_df[[pred_id_col, "answer"]]
        .rename(columns={pred_id_col: "question_id", "answer": "pred_answer"})
        .copy()
    )
    truth_df = (
        truth_df[[truth_id_col, truth_answer_col]]
        .rename(columns={truth_id_col: "question_id", truth_answer_col: "truth_answer"})
        .copy()
    )
    pred_df["question_id"] = pred_df["question_id"].map(safe_text)
    truth_df["question_id"] = truth_df["question_id"].map(safe_text)
    pred_df["pred_answer"] = pred_df["pred_answer"].map(lambda x: safe_text(x).upper())
    truth_df["truth_answer"] = truth_df["truth_answer"].map(lambda x: safe_text(x).upper())

    merged = truth_df.merge(pred_df, on="question_id", how="left")
    pred_answers = merged["pred_answer"].fillna("")
    truth_answers = merged["truth_answer"].fillna("")
    correct_mask = pred_answers == truth_answers
    invalid_mask = ~pred_answers.isin(VALID_ANSWERS)
    missing_mask = pred_answers == ""

    total = int(len(merged))
    correct = int(correct_mask.sum())
    metrics = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid_predictions": int(invalid_mask.sum()),
        "missing_predictions": int(missing_mask.sum()),
    }

    if metrics_path:
        ensure_dir(metrics_path)
        metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    """Entry point CLI cho script đánh giá.

    Input:
        Tham số dòng lệnh --pred, --truth và --metrics.

    Output:
        In metrics ra màn hình và có thể ghi JSON.

    Logic chính:
        Parse tham số, gọi evaluate(), sau đó log các chỉ số quan trọng để người
        dùng biết agent đúng bao nhiêu câu.
    """
    parser = argparse.ArgumentParser(description="Đánh giá pred.csv bằng file nhãn thật.")
    parser.add_argument("--pred", default=str(PROJECT_ROOT / "output" / "pred.csv"))
    parser.add_argument("--truth", required=True)
    parser.add_argument("--metrics", default=str(PROJECT_ROOT / "output" / "metrics.json"))
    args = parser.parse_args()

    metrics = evaluate(Path(args.pred), Path(args.truth), Path(args.metrics))
    log(
        "Kết quả đánh giá: "
        f"correct={metrics['correct']}/{metrics['total']}, "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"invalid={metrics['invalid_predictions']}, "
        f"missing={metrics['missing_predictions']}"
    )


if __name__ == "__main__":
    main()
