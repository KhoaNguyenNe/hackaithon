"""Tạo prompt cho mô hình ngôn ngữ."""

from __future__ import annotations

from app.utils import safe_text


def build_prompt(sample: dict) -> str:
    """Tạo prompt đa ngôn ngữ cho một câu hỏi trắc nghiệm.

    Input:
        sample: Dict đã chuẩn hóa gồm question và options A/B/C/D.

    Output:
        Chuỗi prompt đưa vào LLM.

    Logic chính:
        Prompt giữ nguyên ngôn ngữ gốc của câu hỏi, yêu cầu model suy nghĩ ngắn
        gọn nội bộ và chỉ xuất duy nhất một chữ cái A/B/C/D để dễ parse.
    """
    options = sample.get("options", {}) or {}
    question = safe_text(sample.get("question", ""))
    option_a = safe_text(options.get("A", ""))
    option_b = safe_text(options.get("B", ""))
    option_c = safe_text(options.get("C", ""))
    option_d = safe_text(options.get("D", ""))

    return f"""Bạn là AI Agent chuyên trả lời câu hỏi trắc nghiệm đa lĩnh vực và đa ngôn ngữ.

Nhiệm vụ:
- Đọc kỹ câu hỏi bằng ngôn ngữ gốc.
- So sánh 4 lựa chọn A/B/C/D.
- Chọn đáp án đúng nhất.
- Suy luận ngắn gọn trong nội bộ, không giải thích ra ngoài.
- Chỉ trả lời duy nhất một chữ cái: A, B, C hoặc D.

Câu hỏi:
{question}

Lựa chọn:
A. {option_a}
B. {option_b}
C. {option_c}
D. {option_d}

Đáp án:"""
