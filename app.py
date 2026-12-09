import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from data_loader.dataset import IMAGENET_MEAN, IMAGENET_STD
from model import build_model

st.set_page_config(
    page_title="Medical Segmentation — 3-Model Comparison",
    layout="wide",
)

MODELS_ROOT = Path("./saved/models/medseg")


def format_model_label(arch_cfg: dict, fallback: str = "Model") -> str:
    """Create a clean human-readable model label from config['arch']."""
    m_type = str(arch_cfg.get("model_type", fallback)).lower()
    if m_type == "scratch":
        return "U-Net (Scratch)"
    if m_type in {"unet_pretrained", "pretrained"}:
        backbone = arch_cfg.get("backbone", "")
        return f"U-Net ({backbone})" if backbone else "U-Net (Pretrained)"
    if m_type == "segformer":
        sf_name = str(arch_cfg.get("segformer_name", "SegFormer")).split("/")[-1]
        return f"SegFormer ({sf_name})"
    if m_type == "transunet":
        return "TransUNet"
    return arch_cfg.get("model_type", fallback)


def scan_medseg_runs(root: Path = MODELS_ROOT):
    """
    Scan ./saved/models/medseg for subdirectories containing both
    ``model_best.pth`` and ``config.json``.
    """
    if not root.exists() or not root.is_dir():
        return []

    runs = []
    # Check both direct subdirs and nested timestamp subdirs (e.g. run_name/MMDD_HHMMSS/)
    for cfg_path in sorted(root.rglob("config.json"), reverse=True):
        run_dir = cfg_path.parent
        ckpt_path = run_dir / "model_best.pth"
        if not ckpt_path.exists():
            continue

        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        arch_cfg = cfg.get("arch", {})
        dl_cfg = cfg.get("data_loader", {})
        rel_name = str(run_dir.relative_to(root))
        auto_label = format_model_label(arch_cfg, fallback=run_dir.name)
        dataset_tag = dl_cfg.get("dataset", "unknown")
        img_size = dl_cfg.get("img_size", 256)
        if isinstance(img_size, (list, tuple)):
            img_size = img_size[0]

        runs.append(
            {
                "id": rel_name,
                "display": f"{rel_name}  |  {auto_label} [{dataset_tag}, {img_size}px]",
                "auto_label": auto_label,
                "run_dir": str(run_dir),
                "ckpt_path": str(ckpt_path),
                "cfg_path": str(cfg_path),
                "arch_cfg": arch_cfg,
                "img_size": int(img_size),
                "dataset": dataset_tag,
            }
        )
    return runs


@st.cache_resource(show_spinner=False)
def autoload_model(run_dir_str: str, device_str: str):
    """Autoload model architecture from config.json and weights from model_best.pth."""
    run_dir = Path(run_dir_str)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    arch_cfg = dict(cfg["arch"])
    # Skip downloading pretrained backbone weights since checkpoint already has full weights
    arch_cfg["pretrained"] = False

    device = torch.device(device_str)
    model = build_model(**arch_cfg)

    ckpt = torch.load(
        run_dir / "model_best.pth",
        map_location=device,
        weights_only=False,
    )
    state_dict = (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    )
    clean_state = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state, strict=True)
    model.to(device).eval()
    return model


def compute_dice_iou(pred_bin: np.ndarray, gt_bin: np.ndarray):
    pred_f = pred_bin.astype(bool)
    gt_f = gt_bin.astype(bool)
    inter = np.logical_and(pred_f, gt_f).sum()
    union = np.logical_or(pred_f, gt_f).sum()
    denom = pred_f.sum() + gt_f.sum()

    dice = (2.0 * inter / denom * 100.0) if denom > 0 else 100.0
    iou = (inter / union * 100.0) if union > 0 else 100.0
    return dice, iou


def preprocess_uploaded_image(uploaded_file, img_size: int):
    pil_img = (
        Image.open(uploaded_file)
        .convert("RGB")
        .resize((img_size, img_size), Image.Resampling.BILINEAR)
    )
    tensor = TF.normalize(
        TF.to_tensor(pil_img),
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    )
    return np.array(pil_img), tensor


def preprocess_uploaded_mask(uploaded_file, img_size: int) -> np.ndarray:
    pil_msk = (
        Image.open(uploaded_file)
        .convert("L")
        .resize((img_size, img_size), Image.Resampling.NEAREST)
    )
    msk_np = np.array(pil_msk, dtype=np.float32)
    threshold = 127.5 if msk_np.max() > 1.0 else 0.5
    return (msk_np > threshold).astype(np.uint8)


def predict_mask(
    model, img_tensor: torch.Tensor, device: torch.device, threshold: float
):
    with torch.no_grad():
        logits = model(img_tensor.unsqueeze(0).to(device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    return (probs >= threshold).astype(np.uint8)


def render_comparison_grid(samples, model_names, results_per_model, has_gt: bool):
    """
    Render comparison grid:
    - With Ground Truth:    [Sample #i | Ground truth | Model 1 Dice XX.X% | Model 2 Dice XX.X% | Model 3 Dice XX.X%]
    - Without Ground Truth: [Sample #i | Model 1 | Model 2 | Model 3]
    """
    n_rows = len(samples)
    n_cols = (2 if has_gt else 1) + len(model_names)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.3 * n_cols, 3.3 * n_rows),
        dpi=200,
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (rgb_img, gt_mask) in enumerate(samples):
        col_offset = 0

        # Column 0: Original Image
        ax0 = axes[r, col_offset]
        ax0.imshow(rgb_img)
        ax0.set_title(f"Sample #{r + 1}", fontsize=10, pad=6)
        ax0.axis("off")
        col_offset += 1

        # Column 1 (optional): Ground Truth
        if has_gt:
            ax1 = axes[r, col_offset]
            ax1.imshow(gt_mask, cmap="gray", vmin=0, vmax=1)
            ax1.set_title("Ground truth", fontsize=10, pad=6)
            ax1.axis("off")
            col_offset += 1

        # Remaining columns: 3 Models sequentially
        for m_idx, m_name in enumerate(model_names):
            pred_mask, dice, _ = results_per_model[m_idx][r]
            ax = axes[r, col_offset + m_idx]
            ax.imshow(pred_mask, cmap="gray", vmin=0, vmax=1)
            title = f"{m_name} Dice {dice:.1f}%" if has_gt else m_name
            ax.set_title(title, fontsize=10, pad=6)
            ax.axis("off")

    plt.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


# ======================== SIDEBAR: AUTO-SCAN & SELECT 3 MODELS ========================
st.sidebar.header("1. Chọn 3 Model từ ./saved/models/medseg")
if st.sidebar.button("Làm mới danh sách thư mục"):
    st.cache_resource.clear()

runs = scan_medseg_runs(MODELS_ROOT)
if not runs:
    st.error(
        f"Không tìm thấy thư mục nào chứa `model_best.pth` và `config.json` trong `{MODELS_ROOT.resolve()}`."
    )
    st.stop()

run_options = {r["display"]: r for r in runs}
display_keys = list(run_options.keys())

device_options = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
device_str = st.sidebar.selectbox("Device", device_options, index=0)
threshold = st.sidebar.slider("Ngưỡng phân đoạn (Threshold)", 0.1, 0.9, 0.5, 0.05)

selected_models = []
for i in range(3):
    with st.sidebar.expander(f"Model #{i + 1}", expanded=True):
        default_idx = min(i, len(display_keys) - 1)
        chosen_display = st.selectbox(
            f"Thư mục checkpoint #{i + 1}",
            options=display_keys,
            index=default_idx,
            key=f"run_sel_{i}",
        )
        run_info = run_options[chosen_display]
        custom_label = st.text_input(
            f"Nhãn hiển thị trên ảnh #{i + 1}",
            value=run_info["auto_label"],
            key=f"label_{i}",
        )
        selected_models.append(
            (custom_label.strip() or run_info["auto_label"], run_info)
        )

# ======================== MAIN AREA: UPLOAD & COMPARE ========================
st.title("So sánh trực quan 3 mô hình phân đoạn ảnh y tế")

col_up1, col_up2 = st.columns(2)
with col_up1:
    uploaded_images = st.file_uploader(
        "1. Upload ảnh đầu vào (bắt buộc — có thể chọn nhiều ảnh)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )
with col_up2:
    uploaded_masks = st.file_uploader(
        "2. Upload Ground Truth Mask (tùy chọn — để tính Dice %)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
    )

# Match uploaded masks to images by filename stem if provided
mask_by_stem = {}
if uploaded_masks:
    for f_msk in uploaded_masks:
        stem = Path(f_msk.name).stem.lower()
        for suffix in ("_segmentation", "_mask", "_gt", "_label"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        mask_by_stem[stem] = f_msk

has_gt = bool(uploaded_images and uploaded_masks)
if uploaded_images and uploaded_masks and len(uploaded_masks) != len(uploaded_images):
    st.warning(
        f"Số lượng ảnh ({len(uploaded_images)}) và mask ({len(uploaded_masks)}) chưa khớp. "
        "Hệ thống sẽ ghép theo tên file."
    )

run_btn = st.button(
    "Chạy 3 Model & Tạo ảnh kết quả",
    type="primary",
    use_container_width=True,
    disabled=not uploaded_images,
)

if run_btn and uploaded_images:
    ordered_imgs = sorted(uploaded_images, key=lambda f: f.name)

    # Pair each image with its matching mask (by stem, falling back to positional order)
    paired_files = []
    ordered_masks = (
        sorted(uploaded_masks, key=lambda f: f.name) if uploaded_masks else []
    )
    for idx, f_img in enumerate(ordered_imgs):
        stem = Path(f_img.name).stem.lower()
        f_msk = mask_by_stem.get(stem)
        if f_msk is None and idx < len(ordered_masks):
            f_msk = ordered_masks[idx]
        paired_files.append((f_img, f_msk))

    has_gt = all(f_msk is not None for _, f_msk in paired_files)

    # Display resolution uses the first model's trained img_size
    display_size = selected_models[0][1]["img_size"]
    display_samples = []
    for f_img, f_msk in paired_files:
        rgb_disp, _ = preprocess_uploaded_image(f_img, display_size)
        gt_disp = preprocess_uploaded_mask(f_msk, display_size) if has_gt else None
        display_samples.append((rgb_disp, gt_disp))

    device = torch.device(device_str)
    results_per_model = []
    summary_rows = []

    progress = st.progress(0.0, text="Đang khởi tạo...")
    for m_idx, (m_label, run_info) in enumerate(selected_models):
        progress.progress(
            m_idx / 3.0,
            text=f"Đang autoload & chạy Model {m_idx + 1}/3: {m_label} ({run_info['id']})...",
        )
        model = autoload_model(run_info["run_dir"], device_str)
        m_img_size = run_info["img_size"]

        model_preds = []
        dices, ious = [], []

        for s_idx, (f_img, _) in enumerate(paired_files):
            _, img_tensor = preprocess_uploaded_image(f_img, m_img_size)
            pred = predict_mask(model, img_tensor, device, threshold)

            # Resize predicted mask to match display_size if models were trained at different resolutions
            if pred.shape[0] != display_size or pred.shape[1] != display_size:
                pred = (
                    np.array(
                        Image.fromarray(pred * 255).resize(
                            (display_size, display_size), Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )

            # Resize predicted mask to match display_size if models were trained at different resolutions
            if pred.shape[0] != display_size or pred.shape[1] != display_size:
                pred = (
                    np.array(
                        Image.fromarray(pred * 255).resize(
                            (display_size, display_size), Image.Resampling.NEAREST
                        )
                    )
                    > 127
                )
                pred = pred.astype(np.uint8)

            if has_gt:
                gt_disp = display_samples[s_idx][1]
                dice, iou = compute_dice_iou(pred, gt_disp)
                dices.append(dice)
                ious.append(iou)
            else:
                dice, iou = 0.0, 0.0

            model_preds.append((pred, dice, iou))

        results_per_model.append(model_preds)
        if has_gt:
            summary_rows.append(
                {
                    "Model": m_label,
                    "Checkpoint": run_info["id"],
                    "Mean Dice (%)": round(float(np.mean(dices)), 2),
                    "Mean IoU (%)": round(float(np.mean(ious)), 2),
                }
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    progress.progress(1.0, text="Hoàn tất!")

    grid_buf = render_comparison_grid(
        samples=display_samples,
        model_names=[m[0] for m in selected_models],
        results_per_model=results_per_model,
        has_gt=has_gt,
    )

    st.subheader("Kết quả so sánh")
    st.image(grid_buf, use_container_width=True)

    st.download_button(
        label="Tải ảnh lưới kết quả (PNG)",
        data=grid_buf.getvalue(),
        file_name="medseg_3models_comparison.png",
        mime="image/png",
    )

    if has_gt and summary_rows:
        st.subheader("Chỉ số đánh giá trung bình trên các ảnh đã upload")
        st.table(summary_rows)
