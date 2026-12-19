"""Evaluate the 100% checkpoints and completed DE runs on one fixed test split."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_loader.dataset import MedicalSegmentationDataset
from model import build_loss, build_model

PROJECT = "medseg-vuhaianh-20261214"
BASELINES = [
    ("BASE-SCRATCH-100", "checkpoint/scratch_kvasir_1209_071134"),
    ("BASE-PRETRAINED-100", "checkpoint/pretrained_kvasir_1209_075901"),
    ("BASE-SEGFORMER-100", "checkpoint/segformer_kvasir_1209_081903"),
]
RUN_IDS = [f"DE{i:02d}" for i in range(1, 7)]


def _variant(model_type):
    return {
        "scratch": "U-Net scratch",
        "pretrained": "U-Net pretrained",
        "segformer": "SegFormer",
    }.get(str(model_type).lower(), str(model_type))


def _history_summary(path):
    if not path.is_file():
        return [], None
    history = json.loads(path.read_text(encoding="utf-8"))
    best = max(history, key=lambda row: row.get("val_dice_coeff", float("-inf")), default=None)
    return history, best


def _checkpoint_refs():
    refs = []
    for experiment_id, relative in BASELINES:
        folder = ROOT / relative
        refs.append((experiment_id, folder / "model_best.pth", folder / "history.json"))
    for run_id in RUN_IDS:
        config_path = ROOT / "configs" / f"{run_id}.json"
        run_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        folder = (
            ROOT
            / "checkpoint"
            / "data_efficiency"
            / "models"
            / PROJECT
            / run_config.get("run_id", run_id)
        )
        refs.append((run_id, folder / "model_best.pth", folder / "history.json"))
    return refs


def _evaluate_one(
    experiment_id, checkpoint_path, history_path, test_rows, data_dir,
    train_total, device, batch_size,
):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    arch = dict(config["arch"])
    arch["pretrained"] = False
    model = build_model(**arch)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()

    img_size = config["data_loader"]["img_size"]
    img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
    test_ds = MedicalSegmentationDataset(
        [str(data_dir / row["image"]) for row in test_rows],
        [str(data_dir / row["mask"]) for row in test_rows],
        img_size=img_size,
        augment=False,
        allow_vflip=True,
        allow_color_jitter=True,
    )
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    criterion = build_loss(config["loss"]).to(device)
    rows = []
    offset = 0
    with torch.inference_mode():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            logits = model(images).float()
            batch_loss = criterion(logits, masks)
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > 0.5).float()
            target = (masks > 0.5).float()
            pred_flat = predictions.flatten(1)
            target_flat = target.flatten(1)
            intersection = (pred_flat * target_flat).sum(1)
            pred_sum = pred_flat.sum(1)
            target_sum = target_flat.sum(1)
            dice = (2 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
            union = pred_sum + target_sum - intersection
            iou = (intersection + 1e-6) / (union + 1e-6)
            # Loss implementations return a batch mean; the project uses one
            # sample per item, so repeat it only when batch_size is one.
            if images.shape[0] == 1:
                losses = [float(batch_loss.item())]
            else:
                losses = [
                    float(build_loss(config["loss"])(logits[i : i + 1], masks[i : i + 1]).item())
                    for i in range(images.shape[0])
                ]
            for local_idx in range(images.shape[0]):
                sample = test_rows[offset + local_idx]
                rows.append(
                    {
                        "experiment_id": experiment_id,
                        "sample_id": sample.get("sample_id", Path(sample["image"]).stem),
                        "image": sample["image"],
                        "dice": float(dice[local_idx].item()),
                        "iou": float(iou[local_idx].item()),
                        "loss": losses[local_idx],
                    }
                )
            offset += images.shape[0]

    history, best_history = _history_summary(history_path)
    run_summary_path = checkpoint_path.parent / "run_summary.json"
    run_summary = (
        json.loads(run_summary_path.read_text(encoding="utf-8"))
        if run_summary_path.is_file()
        else {}
    )
    training_complete = experiment_id.startswith("BASE-") or run_summary_path.is_file()
    model_type = str(arch["model_type"]).lower()
    fraction = float(config.get("data_loader", {}).get("train_fraction", 1.0))
    n_train = int(
        run_summary["train_samples"]
        if run_summary.get("train_samples") is not None
        else math.floor(train_total * fraction)
    )
    optimizer_steps = run_summary.get("optimizer_steps")
    optimizer_steps_source = "recorded" if optimizer_steps is not None else None
    if optimizer_steps is None and history:
        batch_size_config = int(config["data_loader"]["batch_size"])
        optimizer_steps = len(history) * math.ceil(n_train / batch_size_config)
        optimizer_steps_source = "derived from completed history epochs and batch size"
    metrics = {
        "experiment_id": experiment_id,
        "model_type": model_type,
        "variant": _variant(model_type),
        "train_fraction": fraction,
        "train_samples": n_train,
        "test_samples": len(rows),
        "test_dice": sum(row["dice"] for row in rows) / max(len(rows), 1),
        "test_iou": sum(row["iou"] for row in rows) / max(len(rows), 1),
        "test_loss": sum(row["loss"] for row in rows) / max(len(rows), 1),
        "best_epoch": checkpoint.get("epoch"),
        "best_validation_dice": checkpoint.get("monitor_best"),
        "training_time_seconds": run_summary.get("training_time_seconds"),
        "optimizer_steps": optimizer_steps,
        "optimizer_steps_source": optimizer_steps_source,
        "epochs_completed": run_summary.get("epochs_completed", len(history) or None),
        "number_of_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        "history_best_val_dice": best_history.get("val_dice_coeff") if best_history else None,
        "training_complete": training_complete,
        "training_status": "complete" if training_complete else "interrupted_or_incomplete",
    }
    del model, checkpoint, criterion, loader, test_ds
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only-baselines", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be at least 1")

    split_path = ROOT / "splits" / "manifest.json"
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    data_dir = ROOT / manifest["data_dir"]
    test_rows = manifest["test"]
    metrics_dir = ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "evaluation.json"
    per_image_path = metrics_dir / "per_image.csv"
    if (metrics_path.exists() or per_image_path.exists()) and not args.overwrite:
        raise FileExistsError("Evaluation outputs already exist; use --overwrite to recompute them.")

    refs = _checkpoint_refs()
    if args.only_baselines:
        refs = refs[: len(BASELINES)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics_all, per_image_all = [], []
    for experiment_id, checkpoint_path, history_path in refs:
        if not checkpoint_path.is_file():
            if experiment_id.startswith("DE"):
                print(f"Skipping {experiment_id}: checkpoint not found yet.")
                continue
            raise FileNotFoundError(f"Required baseline checkpoint missing: {checkpoint_path}")
        print(f"Evaluating {experiment_id} on {device}: {checkpoint_path}", flush=True)
        metrics, per_image = _evaluate_one(
            experiment_id,
            checkpoint_path,
            history_path,
            test_rows,
            data_dir,
            manifest["counts"]["train_100"],
            device,
            args.batch_size,
        )
        metrics_all.append(metrics)
        per_image_all.extend(per_image)
        print(
            f"  n={metrics['test_samples']} dice={metrics['test_dice']:.6f} "
            f"iou={metrics['test_iou']:.6f} loss={metrics['test_loss']:.6f}",
            flush=True,
        )

    metrics_path.write_text(
        json.dumps(
            {
                "split_manifest": split_path.relative_to(ROOT).as_posix(),
                "historical_split_verified": manifest["historical_split_verified"],
                "metrics": metrics_all,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["experiment_id", "sample_id", "image", "dice", "iou", "loss"],
        )
        writer.writeheader()
        writer.writerows(per_image_all)
    print(f"Wrote {metrics_path.relative_to(ROOT)} and {per_image_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
