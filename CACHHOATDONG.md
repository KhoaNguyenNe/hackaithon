# Thuyết Minh Phương Pháp

## Mục Tiêu

Hệ thống nhận file CSV câu hỏi trắc nghiệm, dự đoán một đáp án `A/B/C/D` cho mỗi dòng và ghi `/output/pred.csv` đúng format:

```csv
question_id,answer
```

Hệ thống không sử dụng đáp án thật trong inference. `data/sample_truth.csv` chỉ phục vụ đánh giá local khi người phát triển muốn kiểm thử.

## Luồng Xử Lý

```text
app.main
-> AppConfig.from_env()
-> tìm input CSV trong /data
-> load_samples()
-> AIAgent.predict_batch()
   -> quick rule tổng quát
   -> LLM local scoring A/B/C/D
   -> fallback hợp lệ nếu cần
-> save_predictions()
-> /output/pred.csv
```

## Đọc Dữ Liệu

`app/data_loader.py` tự nhận diện các cột phổ biến:

- ID: `question_id`, `qid`, `id`, `questionid`
- Câu hỏi: `question`, `prompt`, `content`, `query`, `stem`
- Lựa chọn: `A/B/C/D`, `option_a`, `choice_a`, `answer_a`, ...

Nội bộ hệ thống chuẩn hóa mỗi dòng thành:

```python
{
    "question_id": "...",
    "question": "...",
    "options": {
        "A": "...",
        "B": "...",
        "C": "...",
        "D": "..."
    }
}
```

## Agent

`app/agent.py` dùng ba tầng:

1. Quick rule tổng quát cho các dạng chắc chắn như phép toán đơn giản hoặc option xuất hiện trực tiếp trong câu hỏi.
2. Qwen local scoring: format prompt, forward một lần, lấy logits token kế tiếp và so xác suất các chữ `A/B/C/D`.
3. Fallback luôn trả một đáp án hợp lệ nếu model lỗi hoặc không khả dụng.

Cách scoring trực tiếp giúp giảm lỗi format so với generate văn bản rồi parse.

## Không Hardcode Theo Sample

Runtime không đọc `sample_truth.csv` để chọn đáp án và không có bảng rule theo từng câu trong sample. Khi chạy private/public test, hệ thống chỉ đọc CSV đầu vào và model local.

## Docker

Dockerfile:

```dockerfile
ENTRYPOINT ["python", "-m", "app.main"]
```

Khi container chạy:

1. Ưu tiên đọc `/data/private_test.csv`.
2. Nếu không có, đọc `/data/public_test.csv`.
3. Ghi `/output/pred.csv`.

Model `models/qwen3.5-2b` được copy vào image để inference offline, không cần tải model lúc chấm.

## Đánh Giá Local

Nếu có truth file, có thể chạy:

```powershell
python -m app.evaluate --pred output\pred.csv --truth data\sample_truth.csv
```

Bước này chỉ dùng ngoài luồng inference để kiểm tra chất lượng trong môi trường local.
