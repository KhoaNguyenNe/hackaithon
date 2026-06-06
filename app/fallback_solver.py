"""Các chiến lược fallback khi LLM không trả lời được."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional

from app.config import VALID_ANSWERS
from app.utils import safe_text


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "which",
    "who",
    "why",
    "how",
    "la",
    "là",
    "cua",
    "của",
    "va",
    "và",
    "mot",
    "một",
    "nhung",
    "những",
    "cac",
    "các",
    "trong",
    "voi",
    "với",
    "cho",
    "duoc",
    "được",
    "gi",
    "gì",
}

def _strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt để so khớp từ khóa mềm hơn.

    Input:
        text: Chuỗi gốc có thể chứa dấu.

    Output:
        Chuỗi chữ thường, đã bỏ dấu tổ hợp Unicode.

    Logic chính:
        Chuẩn hóa Unicode sang NFD rồi bỏ các ký tự thuộc nhóm dấu. Riêng chữ đ
        được đổi thủ công sang d vì không tách thành dấu tổ hợp.
    """
    normalized = unicodedata.normalize("NFD", text.lower())
    without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return without_marks.replace("đ", "d")


def _tokenize(text: str) -> List[str]:
    """Tách chuỗi thành token phục vụ keyword overlap.

    Input:
        text: Câu hỏi hoặc nội dung đáp án.

    Output:
        Danh sách token đã lower, bỏ dấu và bỏ stopword cơ bản.

    Logic chính:
        Fallback cần chạy offline và nhanh, nên dùng regex Unicode đơn giản thay
        vì phụ thuộc thư viện NLP nặng.
    """
    clean_text = _strip_accents(safe_text(text))
    tokens = re.findall(r"[\w]+", clean_text, flags=re.UNICODE)
    return [token for token in tokens if len(token) > 1 and token not in STOPWORDS]


def _keyword_overlap_score(question_tokens: Iterable[str], option_text: str) -> float:
    """Tính điểm trùng từ khóa giữa câu hỏi và một đáp án.

    Input:
        question_tokens: Token của câu hỏi.
        option_text: Nội dung một lựa chọn.

    Output:
        Điểm overlap dạng float.

    Logic chính:
        Dùng Counter để tính số token chung. Điểm được chuẩn hóa nhẹ theo độ dài
        đáp án để tránh ưu tiên mù quáng cho đáp án quá dài.
    """
    option_tokens = _tokenize(option_text)
    if not option_tokens:
        return 0.0

    q_counter = Counter(question_tokens)
    o_counter = Counter(option_tokens)
    common = sum(min(q_counter[token], o_counter[token]) for token in o_counter)
    return common / math.sqrt(len(option_tokens))


def keyword_overlap_answer(sample: dict) -> Optional[str]:
    """Chọn đáp án bằng overlap từ khóa.

    Input:
        sample: Dict gồm question và options.

    Output:
        A/B/C/D nếu có tín hiệu rõ, ngược lại None.

    Logic chính:
        So sánh từ khóa câu hỏi với từng lựa chọn. Nếu điểm cao nhất lớn hơn 0
        và không bị hòa điểm, hàm trả về lựa chọn có điểm cao nhất.
    """
    question_tokens = _tokenize(safe_text(sample.get("question", "")))
    options = sample.get("options", {}) or {}
    scores = {
        letter: _keyword_overlap_score(question_tokens, safe_text(options.get(letter, "")))
        for letter in VALID_ANSWERS
    }
    best_score = max(scores.values()) if scores else 0.0
    if best_score <= 0:
        return None

    winners = [letter for letter, score in scores.items() if score == best_score]
    return winners[0] if len(winners) == 1 else None


def length_heuristic_answer(sample: dict) -> Optional[str]:
    """Dùng độ dài đáp án khi câu hỏi cần định nghĩa hoặc giải thích khái niệm.

    Input:
        sample: Dict gồm question và options.

    Output:
        A/B/C/D nếu heuristic đủ hợp lý, ngược lại None.

    Logic chính:
        Với câu hỏi kiểu "định nghĩa nào đúng" hoặc "which statement", đáp án
        quá ngắn thường ít thông tin. Hàm chỉ áp dụng khi có dấu hiệu câu hỏi
        yêu cầu mô tả, tránh lạm dụng cho câu hỏi factoid.
    """
    question = _strip_accents(safe_text(sample.get("question", "")))
    triggers = ("definition", "dinh nghia", "statement", "phat bieu", "khai niem", "concept")
    if not any(trigger in question for trigger in triggers):
        return None

    options = sample.get("options", {}) or {}
    lengths = {
        letter: len(_tokenize(safe_text(options.get(letter, ""))))
        for letter in VALID_ANSWERS
    }
    best_length = max(lengths.values()) if lengths else 0
    if best_length < 4:
        return None

    winners = [letter for letter, length in lengths.items() if length == best_length]
    return winners[0] if len(winners) == 1 else None


def balanced_fallback(index: int = 0) -> str:
    """Chọn đáp án cân bằng khi không còn tín hiệu nào.

    Input:
        index: Vị trí câu hỏi trong tập test.

    Output:
        Một trong A/B/C/D.

    Logic chính:
        Thay vì luôn chọn A gây bias lớn, hàm xoay vòng A/B/C/D theo index để
        phân phối đáp án đều hơn khi agent thật sự không biết.
    """
    return VALID_ANSWERS[index % len(VALID_ANSWERS)]


def fallback_answer(sample: dict, index: int = 0) -> str:
    """Chạy toàn bộ chuỗi fallback.

    Input:
        sample: Câu hỏi đã chuẩn hóa.
        index: Vị trí câu hỏi trong batch.

    Output:
        Đáp án hợp lệ A/B/C/D.

    Logic chính:
        Thử keyword overlap và length heuristic. Nếu tất cả đều không chắc chắn,
        dùng balanced fallback để không crash và không tạo output ngoài A/B/C/D.
    """
    for solver in (keyword_overlap_answer, length_heuristic_answer):
        answer = solver(sample)
        if answer in VALID_ANSWERS:
            return answer
    return balanced_fallback(index)
