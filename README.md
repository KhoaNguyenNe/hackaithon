# AI Agent HackAIthon

AI Agent trả lời câu hỏi trắc nghiệm A/B/C/D từ file CSV và ghi kết quả đúng format nộp bài.

## Yêu Cầu Đầu Ra

Container đọc input theo thứ tự:

```text
/data/private_test.csv
/data/public_test.csv
```

Kết quả luôn được ghi ra:

```text
/output/pred.csv
```

`pred.csv` có đúng hai cột:

```csv
question_id,answer
1,A
2,C
```

`answer` luôn thuộc `A`, `B`, `C`, `D`.

## Cấu Trúc

```text
app/
  main.py            Entry point Docker/local
  config.py          Cấu hình input, output, model
  data_loader.py     Đọc CSV linh hoạt, ghi pred.csv
  agent.py           Rule tổng quát -> LLM scoring -> fallback
  prompt_builder.py  Prompt cho model
  fallback_solver.py Fallback không dùng đáp án mẫu
  evaluate.py        Đánh giá local nếu có truth
  utils.py
data/
  sample_test.csv
  sample_truth.csv   Chỉ để test local, không dùng trong inference private/public
models/
  qwen3.5-2b/        Model local chạy offline trong container
scripts/
  download_qwen.py   Tiện ích tải model khi cần chuẩn bị lại workspace
Dockerfile
requirements.txt
CACHHOATDONG.md
```

## Cách Hoạt Động

Pipeline không dò theo `sample_truth.csv` và không hardcode từng câu trong sample.

Luồng inference:

```text
CSV -> normalize question/options -> quick rule tổng quát -> Qwen local scoring A/B/C/D -> fallback hợp lệ -> /output/pred.csv
```

Quick rule chỉ xử lý các dạng tổng quát như phép toán đơn giản hoặc lựa chọn được nhắc trực tiếp. Các câu còn lại được đưa vào model local, chấm xác suất token kế tiếp cho `A/B/C/D` thay vì generate văn bản dài.

## Chạy Local

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m app.main
```

Mặc định local sẽ đọc `data/sample_test.csv` và ghi `output/pred.csv`.

Chạy với file khác:

```powershell
$env:INPUT_PATH="data\sample_test.csv"
$env:OUTPUT_PATH="output\pred.csv"
python -m app.main
```

Đánh giá local nếu có file truth:

```powershell
python -m app.evaluate --pred output\pred.csv --truth data\sample_truth.csv
```

## Chạy Docker

Build image:

```powershell
docker build -t ai-agent-hackaithon:submit .
```

Chạy thử:

```powershell
docker run --rm -v "${PWD}\data:/data" -v "${PWD}\output:/output" ai-agent-hackaithon:submit
```

Dockerfile mặc định cài PyTorch CPU wheel để image nhẹ hơn khi push Docker Hub. Nếu cần bản GPU riêng, nên tách Dockerfile/requirements riêng thay vì để image nộp mặc định kéo toàn bộ CUDA runtime.

## Docker Hub

```powershell
docker login
docker tag ai-agent-hackaithon:submit <dockerhub_user>/ai-agent-hackaithon:submit
docker push <dockerhub_user>/ai-agent-hackaithon:submit
```

## Reproduce

Người chấm có thể reproduce bằng:

```powershell
docker run --rm -v "<folder_chua_test_csv>:/data" -v "<folder_output>:/output" <dockerhub_user>/ai-agent-hackaithon:submit
```

Container tự tìm `/data/private_test.csv` rồi `/data/public_test.csv`, sau đó tạo `/output/pred.csv`.

## Biến Môi Trường

```text
INPUT_PATH          Override input CSV
OUTPUT_PATH         Override pred.csv
MODEL_PATH          Đường dẫn model local
BATCH_SIZE          Batch size scoring
DEVICE              auto, cpu hoặc cuda
MAX_INPUT_TOKENS    Giới hạn token prompt
ENABLE_LLM          0 để test nhanh pipeline không load model
USE_CHAT_TEMPLATE   0 để bỏ chat template
DISABLE_THINKING    0 để không tắt thinking nếu template hỗ trợ
TRUTH_PATH          Chỉ dùng đánh giá local
```

## Lưu Ý

- `.env`, `output/`, `__pycache__/` không cần nộp.
- `sample_truth.csv` được giữ để test local, nhưng runtime private/public không cần và không đọc file truth nếu không có `TRUTH_PATH`.
- Dockerfile không copy `.env`; cấu hình khi chấm nên truyền qua biến môi trường nếu cần.
