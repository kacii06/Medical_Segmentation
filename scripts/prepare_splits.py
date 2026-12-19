"""Create a fixed, nested Kvasir-SEG split manifest for data-efficiency runs."""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_loader.dataset import find_image_mask_pairs, pair_index_digest, split_indices


def _records(image_paths, mask_paths, indices, data_dir):
    root = Path(data_dir).resolve()
    return [
        {
            "sample_id": Path(image_paths[i]).stem,
            "image": Path(image_paths[i]).resolve().relative_to(root).as_posix(),
            "mask": Path(mask_paths[i]).resolve().relative_to(root).as_posix(),
        }
        for i in indices
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/Kvasir-SEG")
    parser.add_argument("--output-dir", default="splits")
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument("--subset-seed", type=int, default=20261214)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    data_dir = (ROOT / args.data_dir).resolve()
    output_dir = (ROOT / args.output_dir).resolve()
    image_paths, mask_paths = find_image_mask_pairs(data_dir)
    if not image_paths:
        raise FileNotFoundError(f"No paired Kvasir images and masks found under {data_dir}")
    if len(image_paths) != len(mask_paths):
        raise ValueError("The image/mask pairing function returned unequal list lengths.")

    output_names = (
        "manifest.json",
        "train_33.json",
        "train_66.json",
        "train_100.json",
        "validation.json",
        "test.json",
    )
    existing = [output_dir / name for name in output_names if (output_dir / name).exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Split output already exists; refusing to replace it: "
            + ", ".join(str(p) for p in existing)
            + ". Use --overwrite only when intentionally regenerating all split files."
        )

    train_idx, valid_idx, test_idx = split_indices(
        len(image_paths), args.validation_ratio, args.test_ratio, args.split_seed
    )
    train_100 = _records(image_paths, mask_paths, train_idx, data_dir)
    validation = _records(image_paths, mask_paths, valid_idx, data_dir)
    test = _records(image_paths, mask_paths, test_idx, data_dir)
    subset_rng = np.random.default_rng(args.subset_seed)
    subset_order = [train_100[i] for i in subset_rng.permutation(len(train_100))]
    n_33 = math.floor(len(train_100) * 0.33)
    n_66 = math.floor(len(train_100) * 0.66)

    manifest = {
        "schema_version": 1,
        "dataset": "kvasir-seg",
        "data_dir": data_dir.relative_to(ROOT).as_posix(),
        "pair_count": len(image_paths),
        "pair_index_sha256": pair_index_digest(image_paths, mask_paths, data_dir),
        "split_method": "Current repository split_indices; permutation prefix for train/validation/test",
        "split_seed": args.split_seed,
        "validation_ratio": args.validation_ratio,
        "test_ratio": args.test_ratio,
        "subset_method": "One fixed permutation of the reconstructed train split; fraction is floor(n * fraction)",
        "subset_seed": args.subset_seed,
        "historical_split_verified": False,
        "historical_split_note": (
            "The 100% checkpoints do not include a per-sample split manifest. "
            "This is reconstructed from the current repository's split code and config, "
            "not independently verified against the original training process."
        ),
        "counts": {
            "train_33": n_33,
            "train_66": n_66,
            "train_100": len(train_100),
            "validation": len(validation),
            "test": len(test),
        },
        "train_order": subset_order,
        "train_33": subset_order[:n_33],
        "train_66": subset_order[:n_66],
        "train_100": train_100,
        "validation": validation,
        "test": test,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "manifest.json": manifest,
        "train_33.json": manifest["train_33"],
        "train_66.json": manifest["train_66"],
        "train_100.json": train_100,
        "validation.json": validation,
        "test.json": test,
    }
    for name, value in files.items():
        (output_dir / name).write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print(f"Paired images: {len(image_paths)}")
    print(f"Train 33/66/100: {n_33}/{n_66}/{len(train_100)}")
    print(f"Validation/test: {len(validation)}/{len(test)}")
    print(f"Pair index SHA-256: {manifest['pair_index_sha256']}")
    print(f"Wrote split files under {output_dir}")
    print("Historical split verified: false")


if __name__ == "__main__":
    main()
