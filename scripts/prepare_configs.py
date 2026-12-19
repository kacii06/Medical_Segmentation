"""Build six isolated configs by cloning the existing 100% baseline configs."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "medseg-vuhaianh-20261214"
ENTITY = "hai-anh-medseg"

EXPERIMENTS = [
    ("DE01", "scratch", "scratch_kvasir_1209_071134", 0.33, "U-Net scratch"),
    ("DE02", "scratch", "scratch_kvasir_1209_071134", 0.66, "U-Net scratch"),
    ("DE03", "pretrained", "pretrained_kvasir_1209_075901", 0.33, "U-Net pretrained"),
    ("DE04", "pretrained", "pretrained_kvasir_1209_075901", 0.66, "U-Net pretrained"),
    ("DE05", "segformer", "segformer_kvasir_1209_081903", 0.33, "SegFormer"),
    ("DE06", "segformer", "segformer_kvasir_1209_081903", 0.66, "SegFormer"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out_dir = ROOT / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)

    for experiment_id, model_type, baseline_dir, fraction, label in EXPERIMENTS:
        source = ROOT / "checkpoint" / baseline_dir / "config.json"
        if not source.is_file():
            raise FileNotFoundError(f"Missing baseline config: {source}")
        destination = out_dir / f"{experiment_id}.json"
        if destination.exists() and not args.overwrite:
            raise FileExistsError(
                f"Refusing to replace {destination}; pass --overwrite to regenerate configs."
            )

        config = json.loads(source.read_text(encoding="utf-8"))
        config["name"] = PROJECT
        config["run_id"] = experiment_id
        config["experiment_id"] = experiment_id
        config["experiment_label"] = label
        config["wandb_entity"] = ENTITY
        config["wandb_run_name"] = f"{experiment_id}-{model_type}-{int(fraction * 100)}pct"
        config["wandb_group"] = "data-efficiency-kvasir"
        loader = config["data_loader"]
        loader["dataset"] = "kvasir"
        loader["data_dir"] = "data/Kvasir-SEG"
        loader["download"] = False
        loader["split_manifest"] = "splits/manifest.json"
        loader["train_fraction"] = fraction
        config["trainer"]["save_dir"] = "checkpoint/data_efficiency"
        # This Windows environment lacks Triton and TensorBoard. These toggles
        # disable optional runtime acceleration/plot logging, not model settings.
        config["trainer"]["compile"] = False
        config["trainer"]["tensorboard"] = False
        config["runtime_adjustments"] = {
            "compile": "disabled because this Windows PyTorch installation has no working Triton",
            "tensorboard": "disabled because TensorBoard is not installed; JSON and W&B logging remain enabled",
        }
        destination.write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
