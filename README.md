# khai-tiny-object

Kế hoạch và mã nguồn cho đề tài tiny object detection (DETR, đặc trưng độ phân giải cao, điều kiện tài nguyên hạn chế) của Đinh Tấn Khải.

- `PLAN.md`: kế hoạch chi tiết 12 tháng (bản 2).
- `BRIEF_PLAN.md`: bản tóm tắt.
- `issues/README.md`: bảng 26 issue biweekly; nội dung đầy đủ nằm ở tab Issues của repo (#1 đến #26).
- `2611.07994v1.pdf`: paper nền ReDHF (arXiv 2611.07994).

Ràng buộc: 6 giờ mỗi tuần, GPU 12 GB, chỉ Python và PyTorch, không Jetson.
Cấu trúc code sẽ tạo ở Issue 01: `configs/ src/ scripts/ docs/ results/ paper/ notes/`.

## Repository layout

- `configs/`: experiment configuration files.
- `src/`: reusable dataset, model, training, evaluation, and deployment code.
- `scripts/`: setup and validation entry points.
- `docs/`: project decisions and sprint reports.
- `results/`: experiment outputs and benchmark evidence.
- `paper/`: paper-related artifacts.
- `notes/`: reading notes and open questions.

## Environment setup

Use Python 3.12 and a CUDA-enabled PyTorch installation:

```powershell
python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pre-commit
pre-commit install
```

Validate the environment:

```powershell
python scripts\env_check.py
```

The check requires CUDA, reports the active GPU and VRAM, and runs a synchronized
FP16 matrix multiplication.

## Development conventions

- Use branch names in the format `issue-XX-short-description`.
- Keep experiment outputs in `results/`.
- Record architectural and workflow decisions in `docs/`.
- Run `pre-commit run --all-files` before opening a pull request.
- Use TensorBoard for experiment logging.
