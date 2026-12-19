# Medical Image Segmentation

Dự án **Đề tài 02 — Nhóm 12 (Bài tập lớn môn Học sâu, UET-VNU)**: so sánh các kiến trúc học sâu, hàm mất mát và đánh giá phân đoạn có gợi ý (SAM) trên ảnh y tế (**Kvasir-SEG** và **ISIC 2018**).

## 1. Phạm vi triển khai

- **3 cấu hình mô hình chính** (`model/model.py`):
  - **U-Net Scratch** (`model_type: "scratch"`): tự cài đặt bằng PyTorch theo Ronneberger et al. (2015).
  - **U-Net Pretrained** (`model_type: "pretrained"`, mặc định `resnet34`): dùng encoder ResNet tiền huấn luyện ImageNet (qua `segmentation-models-pytorch` nếu có, fallback `torchvision`).
  - **SegFormer MiT-B0** (`model_type: "segformer"`, `nvidia/mit-b0`): dùng mô hình và trọng số thư viện Hugging Face Transformers.
- **Các hàm mất mát** (`model/loss.py`): `bce_dice`, `dice`, `focal` (`alpha=0.25, gamma=2.0`), `tversky` (`alpha=0.7` cho FP, `beta=0.3` cho FN).
- **Đánh giá độ hiệu quả dữ liệu (Data Efficiency — Kvasir-SEG):** tập con lồng nhau `33% / 66% / 100%` (`264 / 528 / 800` ảnh train, cố định `100` validation và `100` test, `seed=123`, `subset_seed=20261214`).
- **Đánh giá SAM không tinh chỉnh** (`sam_eval.py`): `facebook/sam-vit-base` với các chế độ prompt `point`, `box`, `box_point`, `mask`. Báo cáo chỉ đánh giá ba chế độ đầu với gợi ý sinh từ mặt nạ gán nhãn, nên kết quả SAM được trình bày riêng.
- **Giao diện demo** (`app.py`): ứng dụng Streamlit so sánh trực quan mặt nạ dự đoán của 3 mô hình.

## 2. Cấu trúc thư mục

```text
Medical_Segmentation/
├── base/                    # BaseDataLoader, BaseModel, BaseTrainer
├── data_loader/             # Dataset, augmentation, hỗ trợ split manifest & train_fraction
├── logger/                  # Logging & TensorBoard visualization
├── model/                   # Kiến trúc (model.py), loss (loss.py), metrics (metric.py)
├── trainer/                 # Vòng lặp huấn luyện, checkpointing, W&B logging
├── utils/                   # Tiện ích JSON/device & metrics phụ trợ
├── configs/                 # Config DE01–DE06 cho thí nghiệm 33%/66% trên Kvasir-SEG
├── splits/                  # Manifest split cố định (train_33/66/100, validation, test)
├── scripts/                 # Tiện ích chuẩn bị split/config, chạy, đánh giá & tổng hợp DE
│   ├── prepare_splits.py
│   ├── prepare_configs.py
│   ├── run_all.py
│   ├── evaluate.py
│   └── summarize.py
├── results/                 # Bảng kết quả CSV/JSON, 5 biểu đồ PNG/PDF và báo cáo tiếng Việt
├── notebooks/               # Notebook minh họa baseline U-Net
├── main.py                  # Entry point huấn luyện chung
├── parse_config.py          # Đọc config JSON và ghi đè tham số CLI
├── test.py                  # Đánh giá checkpoint trên tập train/val/test
├── sam_eval.py              # Đánh giá zero-shot SAM
├── app.py                   # Demo Streamlit
├── config.json              # Config mặc định
├── Makefile
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

> **Lưu ý:** Dữ liệu (`data/`), trọng số mô hình (`checkpoint/`, `checkpoints/`, `*.pth`), log W&B (`wandb/`) và môi trường ảo (`.venv/`) đều được loại trừ trong `.gitignore` và **không** đưa lên GitHub.

## 3. Cài đặt môi trường

Cài PyTorch/torchvision phù hợp CUDA trên máy đích, sau đó cài các gói còn lại từ `requirements.txt` (ghim đúng phiên bản `segmentation-models-pytorch==0.6.0`, `timm==1.0.32`, `transformers==5.25.0`, `huggingface-hub==2.7.0`, `tokenizers==0.23.3`, `wandb==0.31.3` để nạp strict `state_dict` của các checkpoint SegFormer/SMP U-Net):

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## 4. Hướng dẫn chạy nhanh

### Huấn luyện mô hình cơ bản

```powershell
# Chạy theo config.json mặc định
python main.py -c config.json

# Ví dụ chỉ định mô hình, dataset và hàm loss
python main.py -c config.json --model scratch --dataset kvasir --loss bce_dice
python main.py -c config.json --model pretrained --backbone resnet34 --lr 3e-4 --dataset isic
python main.py -c config.json --model segformer --segformer_name nvidia/mit-b0 --lr 1e-4 --dataset kvasir
```

### Đánh giá checkpoint & SAM

```powershell
# Đánh giá checkpoint đã huấn luyện
python test.py --resume checkpoint/<run_dir>/model_best.pth --data_dir data/Kvasir-SEG --split test

# Đánh giá zero-shot SAM (point | box | box_point | mask)
python sam_eval.py --data_dir data/Kvasir-SEG --prompt box
```

### Tái lập thí nghiệm Data Efficiency (33% / 66% / 100% trên Kvasir-SEG)

```powershell
# 1. Xem trước lệnh chạy (không huấn luyện)
python scripts/run_all.py --dry-run

# 2. Huấn luyện các lượt DE01–DE06 (có thể chọn từng ID, ví dụ: DE03 DE04)
python scripts/run_all.py

# 3. Đánh giá trên cùng test manifest cố định và xuất bảng/biểu đồ
python scripts/evaluate.py --overwrite
python scripts/summarize.py --overwrite
```

Các file kết quả đã tổng hợp nằm trong [results/metrics/summary.csv](results/metrics/summary.csv), [results/figures/](results/figures/) và [results/reports/data_efficiency_report_vi.md](results/reports/data_efficiency_report_vi.md).

### Chạy demo Streamlit

```powershell
streamlit run app.py
```

## 5. Ghi chú phương pháp

- Các config `DE01–DE06` tắt `torch.compile` (Windows không có Triton) và tắt TensorBoard khi không cài gói; kiến trúc, loss, optimizer, scheduler và hyperparameters còn lại được giữ nguyên từ baseline.
- `DE02` (U-Net scratch 66%) bị gián đoạn ở epoch 67; kết quả báo cáo lấy từ checkpoint tốt nhất tại epoch 56 và được ghi chú rõ trạng thái `interrupted_or_incomplete` trong `results/metrics/summary.csv`.
- Split 100% được tái dựng từ logic hiện tại (`seed=123`, tỷ lệ `80:10:10`); checkpoint baseline gốc không kèm manifest nên `splits/manifest.json` đánh dấu `historical_split_verified: false`.
