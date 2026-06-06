"""Đọc, chuẩn hóa input CSV và ghi file dự đoán."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from app.config import VALID_ANSWERS
from app.utils import ensure_dir, safe_text


ID_CANDIDATES = ("question_id", "questionid", "qid", "id")
QUESTION_CANDIDATES = ("question", "prompt", "content", "query", "stem")
OPTION_CANDIDATES = {
    "A": ("a", "option_a", "optiona", "choice_a", "choicea", "answer_a", "answera"),
    "B": ("b", "option_b", "optionb", "choice_b", "choiceb", "answer_b", "answerb"),
    "C": ("c", "option_c", "optionc", "choice_c", "choicec", "answer_c", "answerc"),
    "D": ("d", "option_d", "optiond", "choice_d", "choiced", "answer_d", "answerd"),
}


def _canonical_name(name: object) -> str:
    """Chuẩn hóa tên cột để so khớp linh hoạt.

    Input:
        name: Tên cột gốc trong CSV.

    Output:
        Tên cột dạng chữ thường, bỏ ký tự không phải chữ/số.

    Logic chính:
        CSV private/public có thể dùng nhiều style đặt tên cột. Hàm này giúp
        nhận ra option_a, Option A hoặc option-a là cùng một ý nghĩa.
    """
    return re.sub(r"[^a-z0-9]+", "", safe_text(name).lower())


def _build_column_map(columns: Iterable[object]) -> Dict[str, str]:
    """Tạo map từ tên cột chuẩn hóa về tên cột gốc.

    Input:
        columns: Danh sách tên cột của DataFrame.

    Output:
        Dict có key là tên chuẩn hóa và value là tên cột gốc.

    Logic chính:
        Khi có cột trùng sau chuẩn hóa, hàm giữ cột xuất hiện đầu tiên để tránh
        thay đổi dữ liệu ngoài ý muốn.
    """
    result: Dict[str, str] = {}
    for column in columns:
        canonical = _canonical_name(column)
        if canonical and canonical not in result:
            result[canonical] = str(column)
    return result


def _pick_column(column_map: Dict[str, str], candidates: Iterable[str]) -> Optional[str]:
    """Chọn cột đầu tiên khớp với danh sách ứng viên.

    Input:
        column_map: Map tên cột chuẩn hóa sang tên cột gốc.
        candidates: Các tên cột có thể chấp nhận.

    Output:
        Tên cột gốc nếu tìm được, ngược lại là None.

    Logic chính:
        Hàm chuẩn hóa cả ứng viên trước khi tra map, nhờ vậy không phụ thuộc vào
        chữ hoa/thường hoặc dấu gạch dưới trong input.
    """
    for candidate in candidates:
        column = column_map.get(_canonical_name(candidate))
        if column:
            return column
    return None


def _read_csv(path: Path) -> pd.DataFrame:
    """Đọc CSV bằng pandas với fallback encoding.

    Input:
        path: Đường dẫn file CSV cần đọc.

    Output:
        DataFrame chứa dữ liệu thô.

    Logic chính:
        Ưu tiên utf-8-sig để xử lý BOM. Nếu lỗi Unicode, thử latin1 để chương
        trình không crash với file có encoding lạ.
    """
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def _row_question(row: pd.Series, question_col: Optional[str], blocked_cols: set[str]) -> str:
    """Lấy nội dung câu hỏi từ một dòng dữ liệu.

    Input:
        row: Dòng dữ liệu pandas.
        question_col: Tên cột câu hỏi nếu nhận diện được.
        blocked_cols: Các cột đã dùng cho question_id/options để tránh ghép nhầm.

    Output:
        Chuỗi câu hỏi đã chuẩn hóa.

    Logic chính:
        Nếu có cột question/prompt/content thì dùng trực tiếp. Nếu thiếu, hàm
        ghép các cột văn bản còn lại để vẫn tạo được sample hợp lệ.
    """
    if question_col:
        return safe_text(row.get(question_col, ""))

    parts: List[str] = []
    for column, value in row.items():
        if str(column) in blocked_cols:
            continue
        text = safe_text(value)
        if text:
            parts.append(text)
    return " ".join(parts)


def load_samples(path: Path) -> List[dict]:
    """Đọc CSV và chuẩn hóa thành danh sách sample thống nhất.

    Input:
        path: File CSV public/private/sample.

    Output:
        List dict theo format:
        {"question_id": "...", "question": "...", "options": {"A": "...", ...}}.

    Logic chính:
        Hàm tự nhận diện cột question_id/qid, question và A/B/C/D theo nhiều tên
        gọi. Nếu thiếu ID thì tạo theo số thứ tự. Nếu thiếu option nào thì để
        chuỗi rỗng để agent vẫn chạy được.
    """
    df = _read_csv(path)
    column_map = _build_column_map(df.columns)
    id_col = _pick_column(column_map, ID_CANDIDATES)
    question_col = _pick_column(column_map, QUESTION_CANDIDATES)
    option_cols = {
        letter: _pick_column(column_map, candidates)
        for letter, candidates in OPTION_CANDIDATES.items()
    }

    blocked_cols = {column for column in [id_col, question_col, *option_cols.values()] if column}
    samples: List[dict] = []
    for index, row in df.iterrows():
        question_id = safe_text(row.get(id_col, "")) if id_col else ""
        if not question_id:
            question_id = str(index + 1)

        options = {
            letter: safe_text(row.get(column, "")) if column else ""
            for letter, column in option_cols.items()
        }
        samples.append(
            {
                "question_id": question_id,
                "question": _row_question(row, question_col, blocked_cols),
                "options": options,
            }
        )
    return samples


def save_predictions(predictions: List[dict], output_path: Path) -> None:
    """Ghi kết quả dự đoán ra CSV đúng format cuộc thi.

    Input:
        predictions: Danh sách dict có question_id và answer.
        output_path: Nơi ghi file pred.csv.

    Output:
        Không trả về giá trị; tạo file CSV trên đĩa.

    Logic chính:
        Hàm chỉ giữ hai cột question_id và answer. Nếu answer không hợp lệ, hàm
        chuyển về A để bảo đảm output không vi phạm format chấm bài.
    """
    ensure_dir(output_path)
    rows = []
    for item in predictions:
        answer = safe_text(item.get("answer", "")).upper()
        question_id = safe_text(item.get("question_id", "")) or safe_text(item.get("qid", ""))
        rows.append(
            {
                "question_id": question_id,
                "answer": answer if answer in VALID_ANSWERS else "A",
            }
        )
    pd.DataFrame(rows, columns=["question_id", "answer"]).to_csv(output_path, index=False)
