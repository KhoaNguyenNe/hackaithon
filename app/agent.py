"""AI Agent ba tầng: rule-based, LLM local và fallback."""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm import tqdm

from app.config import AppConfig, VALID_ANSWERS
from app.fallback_solver import (
    fallback_answer,
)
from app.prompt_builder import build_prompt
from app.utils import log, safe_text


class AIAgent:
    """Agent trả lời câu hỏi trắc nghiệm đa chủ đề, đa ngôn ngữ.

    Input:
        config: AppConfig chứa đường dẫn model và tham số inference.

    Output:
        Class cung cấp predict_one và predict_batch để sinh đáp án A/B/C/D.

    Logic chính:
        Agent chạy theo 3 tầng:
        1. Rule-based quick solver cho câu rõ ràng hoặc toán đơn giản.
        2. LLM local nếu MODEL_PATH tồn tại và load được.
        3. Fallback heuristic để luôn có đáp án hợp lệ khi LLM lỗi/rỗng.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.tokenizer = None
        self.processor = None
        self.model = None
        self.model_backend = ""
        self.model_loaded = False
        self.llm_call_count = 0
        self.answer_token_ids: Dict[str, List[int]] = {}
        if self.config.enable_llm:
            self._load_model()
        else:
            log("ENABLE_LLM=0 nên agent chỉ dùng rule-based và fallback.")

    def _load_model(self) -> None:
        """Load model local nếu MODEL_PATH hợp lệ.

        Input:
            Không có input trực tiếp; dùng self.config.model_path.

        Output:
            Không trả về giá trị; cập nhật self.model/self.tokenizer nếu thành công.

        Logic chính:
            Chỉ load từ file local bằng local_files_only=True để inference không
            phụ thuộc internet. Nếu thiếu model hoặc thiếu thư viện, agent ghi log
            và tự chuyển sang fallback.
        """
        model_path = safe_text(self.config.model_path)
        if not model_path:
            log("MODEL_PATH chưa được cấu hình, bỏ qua tầng LLM và dùng fallback khi cần.")
            return

        path = Path(model_path)
        if not path.exists():
            log(f"MODEL_PATH không tồn tại: {model_path}. Agent sẽ dùng fallback.")
            return

        if self._should_prefer_image_text_backend(path):
            self._try_load_backends(
                model_path,
                preferred=("image_text_to_text", "causal_lm"),
            )
        else:
            self._try_load_backends(
                model_path,
                preferred=("causal_lm", "image_text_to_text"),
            )

    def _should_prefer_image_text_backend(self, model_path: Path) -> bool:
        """Kiểm tra config để chọn backend phù hợp trước khi load.

        Input:
            model_path: Thư mục model local.

        Output:
            True nếu nên load bằng ImageTextToText trước, ngược lại False.

        Logic chính:
            Qwen3.5 checkpoint có model_type=qwen3_5 và architecture
            ConditionalGeneration. Nếu thử CausalLM trước, quá trình load có thể
            rất chậm hoặc lỗi. Đọc config.json trước giúp tránh bước sai này.
        """
        config_path = model_path / "config.json"
        if not config_path.exists():
            return False

        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            return False

        model_type = str(config.get("model_type", "")).lower()
        architectures = [str(item).lower() for item in config.get("architectures", [])]
        return model_type == "qwen3_5" or any("conditionalgeneration" in item for item in architectures)

    def _try_load_backends(self, model_path: str, preferred: tuple[str, ...]) -> None:
        """Thử load model theo thứ tự backend đã chọn.

        Input:
            model_path: Thư mục model local.
            preferred: Tuple tên backend theo thứ tự ưu tiên.

        Output:
            Không trả về giá trị; cập nhật trạng thái model nếu load thành công.

        Logic chính:
            Mỗi backend được thử trong try/except riêng. Nếu backend đầu không
            phù hợp, agent thử backend tiếp theo. Nếu tất cả đều lỗi, agent chuyển
            sang fallback để chương trình vẫn tạo pred.csv.
        """
        loaders = {
            "causal_lm": self._load_causal_lm,
            "image_text_to_text": self._load_image_text_to_text,
        }

        for backend in preferred:
            try:
                log(f"Đang load model bằng backend {backend}: {model_path}")
                loaders[backend](model_path)
                log(f"Đã load model local bằng backend {backend}: {model_path}")
                return
            except Exception as exc:
                log(f"Không load được backend {backend}: {exc}")

        log("Không load được model local bằng backend nào. Agent sẽ dùng fallback.")
        self.tokenizer = None
        self.processor = None
        self.model = None
        self.model_backend = ""
        self.model_loaded = False

    def _model_kwargs(self) -> Dict[str, Any]:
        """Tạo tham số load model dùng chung cho các backend Transformers.

        Input:
            Không có input trực tiếp; đọc device từ self.config.

        Output:
            Dict tham số truyền vào from_pretrained().

        Logic chính:
            Luôn bật local_files_only để inference không tải model từ internet.
            Nếu DEVICE=auto, Transformers tự chia model lên GPU/CPU bằng
            device_map="auto".
        """
        kwargs: Dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": True,
            "torch_dtype": "auto",
        }
        if self.config.device == "auto":
            kwargs["device_map"] = "auto"
        return kwargs

    def _load_causal_lm(self, model_path: str) -> None:
        """Load model text-generation thông thường.

        Input:
            model_path: Thư mục model local.

        Output:
            Không trả về giá trị; cập nhật tokenizer/model/backend.

        Logic chính:
            Đây là đường load nhanh nhất cho model text-only hoặc checkpoint Qwen
            có head CausalLM. Nếu checkpoint Qwen3.5 là multimodal, hàm có thể lỗi
            và agent sẽ thử backend ImageTextToText.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **self._model_kwargs())
        if self.config.device != "auto":
            self.model.to(torch.device(self.config.device))
        self.model.eval()
        self._prepare_padding(self.tokenizer)
        self.processor = None
        self.model_backend = "causal_lm"
        self.model_loaded = True

    def _load_image_text_to_text(self, model_path: str) -> None:
        """Load backend multimodal tương thích Qwen3.5.

        Input:
            model_path: Thư mục model local.

        Output:
            Không trả về giá trị; cập nhật processor/model/backend.

        Logic chính:
            Một số checkpoint Qwen3.5 trên Hugging Face dùng class
            ImageTextToText. Dù bài toán chỉ có text, backend này vẫn xử lý được
            message dạng text-only qua processor.apply_chat_template().
        """
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            **self._model_kwargs(),
        )
        if self.config.device != "auto":
            self.model.to(torch.device(self.config.device))
        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        self._prepare_padding(self.tokenizer)
        self.model_backend = "image_text_to_text"
        self.model_loaded = True

    def _prepare_padding(self, tokenizer: Any) -> None:
        """Chuẩn bị padding để batch scoring ổn định.

        Input:
            tokenizer: Tokenizer của backend đang dùng.

        Output:
            Không trả về giá trị; cập nhật pad_token và padding_side nếu cần.

        Logic chính:
            Decoder-only model nên dùng left padding khi batch scoring. Nếu
            tokenizer chưa có pad_token, hàm dùng eos_token để tránh lỗi padding.
        """
        if tokenizer is None:
            return
        if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None):
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    def _quick_rule_solver(self, sample: dict) -> Optional[str]:
        """Trả lời nhanh bằng rule khi có tín hiệu chắc chắn.

        Input:
            sample: Câu hỏi đã chuẩn hóa.

        Output:
            A/B/C/D nếu rule đủ chắc chắn, ngược lại None.

        Logic chính:
            Hàm thử toán học đơn giản và trường hợp đáp án được nhắc trực tiếp
            trong câu hỏi. Nếu không đủ tự tin, agent chuyển sang LLM/fallback.
        """
        math_answer = self._solve_simple_math(sample)
        if math_answer:
            return math_answer

        direct_answer = self._solve_direct_mention(sample)
        if direct_answer:
            return direct_answer

        return None

    def _solve_simple_math(self, sample: dict) -> Optional[str]:
        """Giải phép toán số học rất đơn giản trong câu hỏi.

        Input:
            sample: Dict gồm question và options.

        Output:
            A/B/C/D nếu tìm được phép tính và option trùng kết quả.

        Logic chính:
            Hàm xử lý phần trăm, lũy thừa dạng 2³ hoặc 2^3, và biểu thức có thứ
            tự phép toán như "7 + 8 × 2". Biểu thức được parse bằng AST giới hạn,
            không chạy eval trực tiếp trên chuỗi đầu vào.
        """
        question = safe_text(sample.get("question", ""))
        normalized_question = self._normalize_math_text(question)

        percent_match = re.search(
            r"(-?\d+(?:\.\d+)?)\s*%\s*(?:of|cua|của)\s*(-?\d+(?:\.\d+)?)",
            normalized_question,
            flags=re.IGNORECASE,
        )
        if percent_match:
            percent = float(percent_match.group(1))
            base = float(percent_match.group(2))
            return self._answer_from_numeric_result(sample, base * percent / 100)

        if re.search(r"\b(?:0|zero)\s*(?:nhan|times|x|\*)", normalized_question):
            if any(token in normalized_question for token in ("bat ky", "any", "bất kỳ")):
                answer = self._answer_from_numeric_result(sample, 0)
                if answer:
                    return answer

        math_cues = (
            "result",
            "what is",
            "calculate",
            "solve",
            "ket qua",
            "kết quả",
            "bao nhieu",
            "bao nhiêu",
            "tinh",
            "tính",
        )
        if not any(cue in normalized_question.lower() for cue in math_cues):
            return None

        expression_text = self._normalize_math_expression(question)
        expression_pattern = re.compile(
            r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*(?:\*\*|[+\-*/])\s*-?\d+(?:\.\d+)?)+"
        )
        for match in expression_pattern.finditer(expression_text):
            result = self._safe_eval_math_expression(match.group(0))
            if result is None:
                continue
            answer = self._answer_from_numeric_result(sample, result)
            if answer:
                return answer
        return None

    def _normalize_math_text(self, text: str) -> str:
        """Chuẩn hóa nhẹ câu hỏi toán để nhận diện pattern.

        Input:
            text: Câu hỏi gốc.

        Output:
            Chuỗi lower-case đã đổi một số từ toán tiếng Việt sang dạng không dấu.

        Logic chính:
            Hàm chỉ phục vụ nhận diện cue/pattern, không làm thay đổi dữ liệu gốc
            dùng cho prompt LLM.
        """
        normalized = unicodedata.normalize("NFD", safe_text(text).lower())
        without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
        return without_marks.replace("đ", "d")

    def _normalize_math_expression(self, text: str) -> str:
        """Chuyển ký hiệu toán phổ biến sang cú pháp Python an toàn.

        Input:
            text: Câu hỏi gốc có thể chứa ×, ÷, ^ hoặc số mũ Unicode.

        Output:
            Chuỗi biểu thức đã chuẩn hóa toán tử.

        Logic chính:
            Hàm thay ký hiệu nhân/chia/lũy thừa và chuyển superscript như 2³
            thành 2**3 để AST có thể parse.
        """
        superscripts = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")

        def replace_superscript(match: re.Match[str]) -> str:
            base = match.group(1)
            exponent = match.group(2).translate(superscripts)
            return f"{base}**{exponent}"

        expression = re.sub(r"(\d)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", replace_superscript, safe_text(text))
        expression = expression.replace("×", "*").replace("÷", "/").replace("^", "**")
        expression = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", expression)
        return expression

    def _safe_eval_math_expression(self, expression: str) -> Optional[float]:
        """Tính biểu thức toán bằng AST giới hạn.

        Input:
            expression: Chuỗi chỉ gồm số và toán tử số học cơ bản.

        Output:
            Kết quả float nếu biểu thức hợp lệ, ngược lại None.

        Logic chính:
            Hàm chỉ cho phép Constant, UnaryOp và BinOp với +, -, *, /, **.
            Điều này tránh rủi ro thực thi code tùy ý.
        """
        allowed_binops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
        allowed_unary = (ast.UAdd, ast.USub)

        def eval_node(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return float(node.value)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, allowed_unary):
                value = eval_node(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp) and isinstance(node.op, allowed_binops):
                left = eval_node(node.left)
                right = eval_node(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if right == 0:
                        raise ValueError("division by zero")
                    return left / right
                if isinstance(node.op, ast.Pow):
                    return left**right
            raise ValueError("unsupported expression")

        try:
            parsed = ast.parse(expression, mode="eval")
            result = eval_node(parsed)
            if abs(result) > 1e12:
                return None
            return result
        except Exception:
            return None

    def _answer_from_numeric_result(self, sample: dict, result: float) -> Optional[str]:
        """Tìm option trùng với kết quả số.

        Input:
            sample: Câu hỏi đã chuẩn hóa.
            result: Kết quả số đã tính được.

        Output:
            A/B/C/D nếu có option cùng giá trị, ngược lại None.

        Logic chính:
            Hàm parse từng option thành số và so sánh với sai số nhỏ để xử lý cả
            kết quả nguyên lẫn số thực.
        """
        options = sample.get("options", {}) or {}
        for letter in VALID_ANSWERS:
            option_number = self._parse_number(safe_text(options.get(letter, "")))
            if option_number is not None and abs(option_number - result) < 1e-9:
                return letter
        return None

    def _parse_number(self, text: str) -> Optional[float]:
        """Parse số từ một option ngắn.

        Input:
            text: Nội dung lựa chọn.

        Output:
            Số float nếu option là số, ngược lại None.

        Logic chính:
            Chỉ chấp nhận chuỗi gần như chỉ chứa số để tránh parse nhầm trong các
            đáp án dài có nhiều chữ.
        """
        clean = text.replace(",", "").strip()
        if not re.fullmatch(r"-?\d+(?:\.\d+)?", clean):
            return None
        try:
            return float(clean)
        except ValueError:
            return None

    def _solve_direct_mention(self, sample: dict) -> Optional[str]:
        """Bắt trường hợp câu hỏi nhắc trực tiếp một lựa chọn.

        Input:
            sample: Dict gồm question và options.

        Output:
            A/B/C/D nếu chỉ có một option xuất hiện nguyên văn trong question.

        Logic chính:
            Một số câu có ngữ cảnh dài và câu hỏi yêu cầu chọn ý được nhắc lại.
            Nếu duy nhất một option dài hơn 2 ký tự xuất hiện trong câu hỏi, rule
            này trả về option đó; nếu hòa hoặc option quá ngắn thì bỏ qua.
        """
        question = safe_text(sample.get("question", "")).lower()
        if not question:
            return None

        options = sample.get("options", {}) or {}
        candidates: List[str] = []
        for letter in VALID_ANSWERS:
            option_text = safe_text(options.get(letter, "")).lower()
            if len(option_text) >= 3 and option_text in question:
                candidates.append(letter)
        return candidates[0] if len(candidates) == 1 else None

    def _llm_solver(self, sample: dict) -> Optional[str]:
        """Gọi model local để dự đoán đáp án.

        Input:
            sample: Câu hỏi đã chuẩn hóa.

        Output:
            A/B/C/D nếu model scoring được, ngược lại None.

        Logic chính:
            Dùng scoring A/B/C/D trực tiếp ở token kế tiếp. Mọi lỗi đều được bắt
            để một câu lỗi không làm dừng cả batch.
        """
        if not self.model_loaded or self.model is None or self.tokenizer is None:
            return None

        try:
            scored = self._llm_score_batch([sample])
            self.llm_call_count += 1
            if scored and scored[0] in VALID_ANSWERS:
                return scored[0]
        except Exception as exc:
            log(f"Scoring LLM lỗi ở một câu, chuyển fallback: {exc}")
        return None

    def _chat_template_kwargs(self) -> Dict[str, Any]:
        """Tạo kwargs cho apply_chat_template.

        Input:
            Không có input trực tiếp; đọc DISABLE_THINKING từ config.

        Output:
            Dict kwargs có thể gồm enable_thinking=False.

        Logic chính:
            Qwen đời mới có thể hỗ trợ thinking mode. Với bài trắc nghiệm, ta tắt
            thinking nếu template hỗ trợ để logits ở vị trí đáp án tập trung hơn.
        """
        return {"enable_thinking": False} if self.config.disable_thinking else {}

    def _move_inputs_to_model(self, encoded: Dict[str, Any]) -> Dict[str, Any]:
        """Đưa tensor input sang device phù hợp.

        Input:
            encoded: Dict tensor do tokenizer/processor tạo.

        Output:
            Dict tensor đã được chuyển device nếu cần.

        Logic chính:
            Với DEVICE=cpu/cuda, chuyển input sang model.device. Với device_map
            auto, vẫn cố chuyển về device chính nếu model expose thuộc tính này.
            Giá trị không phải tensor được giữ nguyên.
        """
        if not hasattr(self.model, "device"):
            return encoded

        moved = {}
        for key, value in encoded.items():
            moved[key] = value.to(self.model.device) if hasattr(value, "to") else value
        return moved

    def _get_answer_token_ids(self) -> Dict[str, List[int]]:
        """Lấy token id đại diện cho các đáp án A/B/C/D.

        Input:
            Không có input trực tiếp; dùng tokenizer của model đã load.

        Output:
            Dict ánh xạ A/B/C/D sang danh sách token id có thể biểu diễn chữ đó.

        Logic chính:
            Tokenizer có thể mã hóa "A" và " A" thành token khác nhau. Hàm lấy
            một vài biến thể phổ biến rồi scoring dùng điểm cao nhất trong các
            biến thể đó cho từng chữ cái.
        """
        if self.answer_token_ids:
            return self.answer_token_ids

        variants = {
            letter: (letter, f" {letter}", f"\n{letter}")
            for letter in VALID_ANSWERS
        }
        token_ids: Dict[str, List[int]] = {}
        for letter, texts in variants.items():
            ids: List[int] = []
            for text in texts:
                encoded = self.tokenizer.encode(text, add_special_tokens=False)
                if encoded:
                    ids.append(int(encoded[0]))
            token_ids[letter] = sorted(set(ids))

        self.answer_token_ids = token_ids
        return token_ids

    def _best_answer_from_logits(self, logits: Any) -> Optional[str]:
        """Chọn đáp án có log-prob cao nhất từ logits token tiếp theo.

        Input:
            logits: Tensor logits tại vị trí ngay trước đáp án.

        Output:
            A/B/C/D nếu score được, ngược lại None.

        Logic chính:
            Hàm log_softmax logits rồi lấy điểm cao nhất của các token đại diện
            cho từng chữ A/B/C/D. Đáp án có điểm lớn nhất được chọn.
        """
        import torch

        token_ids = self._get_answer_token_ids()
        if not all(token_ids.get(letter) for letter in VALID_ANSWERS):
            return None

        log_probs = torch.log_softmax(logits, dim=-1)
        scores: Dict[str, float] = {}
        for letter in VALID_ANSWERS:
            ids = torch.tensor(token_ids[letter], device=logits.device)
            scores[letter] = float(log_probs.index_select(0, ids).max().item())
        return max(scores, key=scores.get)

    def _llm_score_batch(self, samples: List[dict]) -> List[Optional[str]]:
        """Dự đoán bằng cách scoring trực tiếp A/B/C/D.

        Input:
            samples: Danh sách câu hỏi cần LLM chấm điểm.

        Output:
            Danh sách đáp án A/B/C/D hoặc None cùng thứ tự input.

        Logic chính:
            Thay vì generate chữ cái, hàm format prompt, chạy một forward pass,
            lấy logits token kế tiếp ở cuối prompt rồi so log-prob của A/B/C/D.
            Cách này tránh lỗi parse và thường ổn định hơn cho trắc nghiệm.
        """
        import torch

        if not samples:
            return []

        prompts = [build_prompt(sample) for sample in samples]

        if self.model_backend == "image_text_to_text":
            texts = [self._format_processor_prompt(prompt) for prompt in prompts]
            encoded = self.processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_input_tokens,
            )
        else:
            texts = [self._format_tokenizer_prompt(prompt) for prompt in prompts]
            encoded = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_input_tokens,
            )

        encoded = self._move_inputs_to_model(encoded)
        with torch.inference_mode():
            outputs = self.model(**encoded, use_cache=False)

        logits = outputs.logits
        attention_mask = encoded.get("attention_mask")
        if attention_mask is None:
            next_logits = logits[:, -1, :]
        else:
            positions = torch.arange(logits.shape[1], device=logits.device)
            mask = attention_mask.to(device=logits.device, dtype=positions.dtype)
            last_indices = (mask * positions.unsqueeze(0)).max(dim=1).values
            batch_indices = torch.arange(logits.shape[0], device=logits.device)
            next_logits = logits[batch_indices, last_indices, :]

        return [self._best_answer_from_logits(row) for row in next_logits]

    def _format_tokenizer_prompt(self, prompt: str) -> str:
        """Format prompt bằng chat template nhưng chưa tokenize.

        Input:
            prompt: Prompt MCQ.

        Output:
            Chuỗi prompt đã có chat template nếu tokenizer hỗ trợ.

        Logic chính:
            Batch scoring cần có danh sách chuỗi cùng format. Hàm này dùng
            apply_chat_template(tokenize=False) cho Qwen chat/instruct.
        """
        if not self.config.use_chat_template or not hasattr(self.tokenizer, "apply_chat_template"):
            return prompt

        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "add_generation_prompt": True,
            "tokenize": False,
            **self._chat_template_kwargs(),
        }
        try:
            return self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def _format_processor_prompt(self, prompt: str) -> str:
        """Format prompt text-only cho processor multimodal.

        Input:
            prompt: Prompt MCQ.

        Output:
            Chuỗi prompt đã được bọc chat template.

        Logic chính:
            Qwen3.5 multimodal nhận message content dạng list. Hàm chuyển prompt
            text-only thành chuỗi để processor có thể tokenize theo batch.
        """
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]
        kwargs = {
            "add_generation_prompt": True,
            "tokenize": False,
            **self._chat_template_kwargs(),
        }
        try:
            return self.processor.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return self.processor.apply_chat_template(messages, **kwargs)

    def predict_one(self, sample: dict, index: int = 0) -> str:
        """Dự đoán đáp án cho một câu hỏi.

        Input:
            sample: Dict gồm question_id, question và options.
            index: Vị trí câu hỏi trong tập dữ liệu.

        Output:
            Một ký tự A/B/C/D.

        Logic chính:
            Chạy rule-based trước để tiết kiệm thời gian. Nếu không có đáp án,
            thử LLM local. Nếu LLM không khả dụng hoặc output lỗi, dùng fallback
            để luôn trả về đáp án hợp lệ.
        """
        for solver in (self._quick_rule_solver, self._llm_solver):
            answer = solver(sample)
            if answer in VALID_ANSWERS:
                return answer
        return fallback_answer(sample, index=index)

    def predict_batch(self, samples: List[dict]) -> List[str]:
        """Dự đoán đáp án cho danh sách câu hỏi.

        Input:
            samples: Danh sách sample đã chuẩn hóa.

        Output:
            Danh sách đáp án A/B/C/D cùng thứ tự input.

        Logic chính:
            Rule-based xử lý trước các câu chắc chắn. Các câu còn lại được đưa
            vào LLM bằng scoring A/B/C/D theo batch. Nếu LLM không khả dụng hoặc
            scoring lỗi, fallback đảm bảo luôn có đáp án hợp lệ.
        """
        answers: List[Optional[str]] = [None] * len(samples)
        pending: List[tuple[int, dict]] = []
        stats = {
            "total": len(samples),
            "quick_rule": 0,
            "pre_solve_error_fallback": 0,
            "pending_llm": 0,
            "sent_to_llm": 0,
            "llm_batches": 0,
            "llm_success": 0,
            "llm_score_fail_fallback": 0,
            "not_sent_to_llm_fallback": 0,
        }

        for index, sample in enumerate(tqdm(samples, desc="Pre-solving", unit="q")):
            try:
                answer = self._quick_rule_solver(sample)
                if answer in VALID_ANSWERS:
                    answers[index] = answer
                    stats["quick_rule"] += 1
                    continue

                pending.append((index, sample))
            except Exception as exc:
                log(f"Lỗi không mong muốn ở question_id={sample.get('question_id')}: {exc}")
                answers[index] = fallback_answer(sample, index=index)
                stats["pre_solve_error_fallback"] += 1

        stats["pending_llm"] = len(pending)
        log(
            "Thống kê pre-solve: "
            f"total={stats['total']}, "
            f"quick_rule={stats['quick_rule']}, "
            f"cần_LLM={stats['pending_llm']}, "
            f"fallback_do_lỗi={stats['pre_solve_error_fallback']}"
        )

        batch_size = max(1, self.config.batch_size)
        if self.model_loaded and pending:
            llm_items = pending
            stats["sent_to_llm"] = len(llm_items)
            stats["llm_batches"] = (len(llm_items) + batch_size - 1) // batch_size
            log(
                "Thống kê LLM: "
                "method=scoring, "
                f"đưa_vào_LLM={stats['sent_to_llm']}/{stats['pending_llm']}, "
                f"batch_size={batch_size}, "
                f"số_batch={stats['llm_batches']}"
            )
            for start in tqdm(range(0, len(llm_items), batch_size), desc="LLM", unit="batch"):
                chunk = llm_items[start : start + batch_size]
                chunk_samples = [sample for _, sample in chunk]
                try:
                    chunk_answers = self._llm_score_batch(chunk_samples)
                    self.llm_call_count += len(chunk_samples)
                except Exception as exc:
                    log(f"Batch scoring LLM lỗi, thử lại từng câu: {exc}")
                    chunk_answers = [self._llm_solver(sample) for sample in chunk_samples]

                for (sample_index, sample), answer in zip(chunk, chunk_answers):
                    if answer in VALID_ANSWERS:
                        answers[sample_index] = answer
                        stats["llm_success"] += 1
                    else:
                        answers[sample_index] = fallback_answer(sample, index=sample_index)
                        stats["llm_score_fail_fallback"] += 1
        elif pending:
            log(f"Bỏ qua LLM cho {len(pending)} câu pending vì model_chưa_load.")

        for index, sample in pending:
            if answers[index] is None:
                answers[index] = fallback_answer(sample, index=index)
                stats["not_sent_to_llm_fallback"] += 1

        if self.model_loaded:
            log(f"Số lần đã gọi LLM: {self.llm_call_count}")
        log(
            "Tổng kết pipeline: "
            f"quick_rule={stats['quick_rule']}, "
            f"LLM_thành_công={stats['llm_success']}, "
            f"fallback_scoring_LLM={stats['llm_score_fail_fallback']}, "
            f"fallback_không_LLM={stats['not_sent_to_llm_fallback']}, "
            f"fallback_lỗi_pre_solve={stats['pre_solve_error_fallback']}"
        )
        return [answer if answer in VALID_ANSWERS else fallback_answer(samples[index], index=index) for index, answer in enumerate(answers)]
