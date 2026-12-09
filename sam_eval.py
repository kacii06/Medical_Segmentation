"""Zero-shot evaluation of the Segment Anything Model (SAM) on the project's test split.

SAM is promptable and not trained on this dataset, so every image gets prompts derived from
its ground-truth mask (standard protocol for zero-shot medical evaluation, e.g. MedSAM):

    box        the tight bounding box of the lesion
    point      one foreground click: the mask pixel closest to the lesion centroid
    box+point  combined tight bounding box + foreground centroid click
    mask       a rough/low-resolution (32x32) segmentation mask logit used to guide the output

The split (same seed / ratios as main.py) and resolution (``data_loader.img_size``) match the
supervised models, so the Dice / IoU numbers are directly comparable with ``test.py``.
Note that prompts use ground-truth information, which the supervised U-Net and SegFormer do
not receive; report SAM with that caveat.

    python sam_eval.py --data_dir data/kvasir-seg
    python sam_eval.py --model_name facebook/sam-vit-large --num_vis 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


ALL_PROMPTS = ["box", "point", "box+point", "mask"]


# --------------------------------------------------------------------------- #
# Torch-free helpers
# --------------------------------------------------------------------------- #
def load_pair(image_path, mask_path, img_size):
    """RGB PIL image and boolean mask, resized exactly like dataset.py does."""
    image = (
        Image.open(image_path)
        .convert("RGB")
        .resize(img_size, Image.Resampling.BILINEAR)
    )
    mask = Image.open(mask_path).convert("L").resize(img_size, Image.Resampling.NEAREST)
    return image, np.array(mask, dtype=np.float32) > 127.5


def mask_to_box(mask):
    """Tight [x_min, y_min, x_max, y_max] box (pixel coordinates) around a boolean mask."""
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def mask_to_point(mask):
    """[x, y] of the foreground pixel closest to the centroid (always inside the mask)."""
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return [float(xs[i]), float(ys[i])]


def mask_to_coarse_logits(mask, coarse_size=32, sam_mask_size=256, logit_scale=10.0):
    """Simulate a rough low-res mask prompt (shape [1, 1, 256, 256] float32 logits)."""
    pil_mask = Image.fromarray((mask.astype(np.uint8) * 255))
    low_res = pil_mask.resize((coarse_size, coarse_size), Image.Resampling.BILINEAR)
    upsampled = low_res.resize(
        (sam_mask_size, sam_mask_size), Image.Resampling.BILINEAR
    )
    prob = np.array(upsampled, dtype=np.float32) / 255.0
    logits = (prob - 0.5) * 2.0 * logit_scale
    return logits[None, None, :, :]  # [1, 1, 256, 256]


def dice_iou(pred, gt, smooth=1e-6):
    """Dice and IoU of two boolean masks (same formula as model.dice_coeff / iou_score)."""
    pred, gt = pred.astype(np.float64), gt.astype(np.float64)
    inter = (pred * gt).sum()
    dice = (2.0 * inter + smooth) / (pred.sum() + gt.sum() + smooth)
    iou = (inter + smooth) / (pred.sum() + gt.sum() - inter + smooth)
    return float(dice), float(iou)


# --------------------------------------------------------------------------- #
# SAM inference
# --------------------------------------------------------------------------- #
def build_prompt_kwargs(mask, prompt):
    """Construct processor keyword arguments for the requested prompt mode."""
    if prompt == "box":
        return {"input_boxes": [[mask_to_box(mask)]]}
    if prompt == "point":
        return {"input_points": [[mask_to_point(mask)]], "input_labels": [[1]]}
    if prompt == "box+point":
        return {
            "input_boxes": [[mask_to_box(mask)]],
            "input_points": [[mask_to_point(mask)]],
            "input_labels": [[1]],
        }
    if prompt == "mask":
        return {"input_masks": mask_to_coarse_logits(mask)}
    raise ValueError(f"Unknown prompt '{prompt}' (choose from {ALL_PROMPTS})")


def predict_with_embeddings(
    model, processor, image_embeddings, base_inputs, mask, prompt, device
):
    """Decode a mask using precomputed image embeddings and a prompt derived from ``mask``."""
    import torch

    prompt_kwargs = build_prompt_kwargs(mask, prompt)
    # Process dummy image only to transform prompt coordinates/masks into SAM's input space
    dummy_img = Image.new(
        "RGB",
        (
            base_inputs["original_sizes"][0][1].item(),
            base_inputs["original_sizes"][0][0].item(),
        ),
    )
    prompt_inputs = processor(
        images=dummy_img, return_tensors="pt", **prompt_kwargs
    ).to(device)
    prompt_inputs.pop("pixel_values", None)

    with torch.no_grad():
        outputs = model(
            image_embeddings=image_embeddings,
            multimask_output=False,
            **prompt_inputs,
        )
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        base_inputs["original_sizes"].cpu(),
        base_inputs["reshaped_input_sizes"].cpu(),
    )
    return masks[0][0, 0].numpy().astype(bool)


def evaluate(model, processor, pairs, prompts, device, img_size, num_vis=0):
    import torch

    scores = {p: {"dice": [], "iou": [], "seconds": 0.0} for p in prompts}
    n_skipped, vis = 0, []

    for idx, (image_path, mask_path) in enumerate(pairs):
        image, gt = load_pair(image_path, mask_path, img_size)
        if not gt.any():
            n_skipped += 1
            continue

        # Compute image embedding once per image and share across all prompts
        if device.type == "cuda":
            torch.cuda.synchronize()
        enc_start = time.time()
        base_inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_embeddings = model.get_image_embeddings(base_inputs["pixel_values"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        enc_time = time.time() - enc_start

        preds = {}
        for prompt in prompts:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dec_start = time.time()
            pred = predict_with_embeddings(
                model, processor, image_embeddings, base_inputs, gt, prompt, device
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            # Include shared encoder time + prompt-specific decoder time for fair latency
            scores[prompt]["seconds"] += enc_time + (time.time() - dec_start)

            dice, iou = dice_iou(pred, gt)
            scores[prompt]["dice"].append(dice)
            scores[prompt]["iou"].append(iou)
            preds[prompt] = (pred, dice)

        if len(vis) < num_vis:
            vis.append((image, gt, preds))
        if (idx + 1) % 20 == 0:
            print(f"  {idx + 1}/{len(pairs)} images")

    results = {}
    for prompt, s in scores.items():
        n = len(s["dice"])
        results[prompt] = {
            "dice": float(np.mean(s["dice"])) if n else float("nan"),
            "dice_std": float(np.std(s["dice"])) if n else float("nan"),
            "iou": float(np.mean(s["iou"])) if n else float("nan"),
            "iou_std": float(np.std(s["iou"])) if n else float("nan"),
            "latency_ms": s["seconds"] / max(n, 1) * 1000.0,
            "fps": n / max(s["seconds"], 1e-9),
        }
    return results, n_skipped, vis


def save_visualization(vis, prompts, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    n = len(vis)
    cols = 2 + len(prompts)
    fig, axes = plt.subplots(n, cols, figsize=(3.4 * cols, 3.4 * n), squeeze=False)

    for i, (image, gt, preds) in enumerate(vis):
        box = mask_to_box(gt)
        pt = mask_to_point(gt)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"Sample #{i + 1}", fontsize=10, fontweight="bold")

        axes[i, 1].imshow(gt, cmap="gray")
        axes[i, 1].set_title("Ground Truth", fontsize=10, fontweight="bold")

        for j, prompt in enumerate(prompts):
            ax = axes[i, 2 + j]
            pred, dice = preds[prompt]
            ax.imshow(image)
            # Overlay predicted mask in cyan
            overlay = np.zeros((*pred.shape, 4), dtype=np.float32)
            overlay[pred] = [0.0, 0.85, 1.0, 0.45]
            ax.imshow(overlay)

            # Draw prompt cues on the panel
            if "box" in prompt:
                rect = patches.Rectangle(
                    (box[0], box[1]),
                    box[2] - box[0],
                    box[3] - box[1],
                    linewidth=1.8,
                    edgecolor="#00FF66",
                    facecolor="none",
                )
                ax.add_patch(rect)
            if "point" in prompt:
                ax.scatter(
                    [pt[0]],
                    [pt[1]],
                    c="#FF2A2A",
                    s=70,
                    marker="*",
                    edgecolors="white",
                    linewidths=0.8,
                )

            ax.set_title(f"SAM [{prompt}]\nDice: {dice * 100:.1f}%", fontsize=9.5)

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="Zero-shot SAM evaluation across all prompt modes (Dice / IoU)"
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.json",
        help="read data_dir / img_size / splits from here",
    )
    parser.add_argument(
        "--data_dir", default=None, help="override data_loader.data_dir"
    )
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument(
        "--model_name",
        default="facebook/sam-vit-base",
        help="Hugging Face SAM checkpoint: facebook/sam-vit-base | -large | -huge",
    )
    parser.add_argument(
        "--prompt",
        nargs="+",
        default=ALL_PROMPTS,
        choices=ALL_PROMPTS,
        help="prompt modes to evaluate and visualize together (defaults to all)",
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=None,
        help="evaluate only the first N images (quick check)",
    )
    parser.add_argument(
        "--num_vis",
        type=int,
        default=4,
        help="number of qualitative examples to save (0 = none)",
    )
    parser.add_argument("--out", default="saved/sam_zero_shot_metrics.json")
    parser.add_argument("--fig", default="saved/figures/sam_zero_shot.png")
    args = parser.parse_args()

    try:
        from transformers import SamModel, SamProcessor
    except ImportError as e:
        raise SystemExit(
            "SAM needs 'transformers': pip install transformers (or uv sync --extra transformers)"
        ) from e

    from data_loader.dataset import ensure_dataset, find_image_mask_pairs, split_indices
    from utils import prepare_device, read_json

    cfg = read_json(args.config)["data_loader"]
    data_dir = args.data_dir or cfg["data_dir"]
    img_size = cfg["img_size"]
    img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)

    ensure_dataset(data_dir, cfg.get("download", True))
    image_paths, mask_paths = find_image_mask_pairs(data_dir)
    if not image_paths:
        raise SystemExit(f"No image/mask pairs found in '{data_dir}'.")

    _, val_idx, test_idx = split_indices(
        len(image_paths), cfg["validation_split"], cfg["test_split"], seed=123
    )
    idx = test_idx if args.split == "test" else val_idx
    if args.max_images:
        idx = idx[: args.max_images]
    pairs = [(image_paths[i], mask_paths[i]) for i in idx]
    if not pairs:
        raise SystemExit(
            f"The '{args.split}' split is empty; adjust validation_split / test_split."
        )

    device, _ = prepare_device(1)
    print(f"Loading {args.model_name} on {device} ...")
    processor = SamProcessor.from_pretrained(args.model_name)
    model = SamModel.from_pretrained(args.model_name).to(device).eval()

    print(f"Evaluating {len(pairs)} {args.split} images, prompts: {args.prompt}")
    results, n_skipped, vis = evaluate(
        model, processor, pairs, args.prompt, device, img_size, args.num_vis
    )

    report = {
        "model": args.model_name,
        "split": args.split,
        "img_size": list(img_size),
        "n_images": len(pairs) - n_skipped,
        "n_skipped_empty_mask": n_skipped,
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=4))
    print(json.dumps(report, indent=4))

    if vis:
        save_visualization(vis, args.prompt, args.fig)
        print(f"Saved qualitative examples to {args.fig}")


if __name__ == "__main__":
    main()
