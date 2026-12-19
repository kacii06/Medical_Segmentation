import glob
import hashlib
import json
import os
import shutil
import ssl
import urllib.request
import zipfile
from pathlib import Path

import certifi
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

context = ssl.create_default_context(cafile=certifi.where())

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DATASET_ALIASES = {
    "kvasir": "kvasir",
    "kvasir-seg": "kvasir",
    "kvasir_seg": "kvasir",
    "isic": "isic",
    "isic2018": "isic",
    "isic-2018": "isic",
    "isic_2018": "isic",
    "vindr": "vindr-cxr",
    "vindr-cxr": "vindr-cxr",
    "vindr_cxr": "vindr-cxr",
}

DATASET_CONFIGS = {
    "kvasir": {
        "default_dir": "data/kvasir-seg",
        "url": "https://www.kaggle.com/api/v1/datasets/download/fkarimovv/kvasir-seg",
        "zip_name": "kvasir-seg.zip",
        "allow_vflip": True,
        "allow_color_jitter": True,
        "manual_hint": (
            "Download Kvasir-SEG from Kaggle and extract into '{data_dir}' "
            "so it contains 'images/' and 'masks/'."
        ),
    },
    "isic": {
        "default_dir": "data/isic",
        "url": "https://www.kaggle.com/api/v1/datasets/download/tschandl/isic2018-challenge-task1-data-segmentation",
        "zip_name": "isic2018-seg.zip",
        "allow_vflip": True,
        "allow_color_jitter": True,
        "manual_hint": (
            "Download ISIC Task 1 Segmentation (e.g., ISIC 2018) and extract into '{data_dir}'. "
            "Supports 'images/' + 'masks/' or '*_Input/' + '*_GroundTruth/' (*_segmentation.png)."
        ),
    },
    "vindr-cxr": {
        "default_dir": "data/vindr-cxr",
        "url": None,  # PhysioNet / Kaggle VinDr-CXR requires credentials or manual download
        "zip_name": "vindr-cxr.zip",
        "allow_vflip": False,       # Chest X-rays have fixed top-bottom anatomy
        "allow_color_jitter": False, # Chest X-rays are grayscale
        "manual_hint": (
            "Place preprocessed VinDr-CXR images and binary lesion/lung masks inside '{data_dir}' "
            "(e.g., '{data_dir}/images/' and '{data_dir}/masks/')."
        ),
    },
}


def normalize_dataset_name(dataset):
    if dataset is None:
        return "kvasir"
    key = str(dataset).strip().lower()
    if key not in DATASET_ALIASES:
        supported = ", ".join(sorted(DATASET_CONFIGS.keys()))
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose from: {supported}")
    return DATASET_ALIASES[key]


def resolve_data_dir(data_dir, dataset="kvasir"):
    """
    Resolve the target directory for ``dataset``.
    If ``data_dir`` is None, returns the dataset's default folder (e.g. ``data/isic``).
    If ``data_dir`` is a shared root like ``data`` (which does not directly hold pairs),
    automatically scopes it to ``<data_dir>/<dataset-folder>``.
    """
    canonical = normalize_dataset_name(dataset)
    default_dir = Path(DATASET_CONFIGS[canonical]["default_dir"])

    if data_dir is None or str(data_dir).strip() == "":
        return str(default_dir)

    p = Path(data_dir)
    if p.name.lower() in {"data", "datasets"} and not find_image_mask_pairs(p)[0]:
        return str(p / default_dir.name)
    return str(p)


class MedicalSegmentationDataset(Dataset):
    """
    Map-style dataset for binary medical image segmentation (Kvasir-SEG, ISIC, VinDr-CXR).
    Returns ``(image [3,H,W], mask [1,H,W])``.
    """

    def __init__(
        self,
        image_paths,
        mask_paths,
        img_size=(256, 256),
        augment=False,
        allow_vflip=True,
        allow_color_jitter=True,
    ):
        super().__init__()
        assert len(image_paths) == len(mask_paths), (
            f"Number of images ({len(image_paths)}) and masks ({len(mask_paths)}) must match"
        )
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.img_size = tuple(img_size)
        self.augment = augment
        self.allow_vflip = allow_vflip
        self.allow_color_jitter = allow_color_jitter

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        image = image.resize(self.img_size, Image.Resampling.BILINEAR)
        mask = mask.resize(self.img_size, Image.Resampling.NEAREST)

        image = TF.to_tensor(image)

        # Support both {0, 255} masks (Kvasir/ISIC) and {0, 1} masks (VinDr-CXR)
        mask_np = np.array(mask, dtype=np.float32)
        threshold = 127.5 if mask_np.max() > 1.0 else 0.5
        mask = torch.from_numpy((mask_np > threshold).astype(np.float32)).unsqueeze(0)

        if self.augment:
            if np.random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)

            if self.allow_vflip and np.random.random() < 0.5:
                image, mask = TF.vflip(image), TF.vflip(mask)

            if np.random.random() < 0.7:
                angle = np.random.uniform(-20.0, 20.0)
                translate = [
                    np.random.uniform(-0.05, 0.05) * self.img_size[1],
                    np.random.uniform(-0.05, 0.05) * self.img_size[0],
                ]
                scale = np.random.uniform(0.9, 1.1)
                shear = [np.random.uniform(-5.0, 5.0)]

                image = TF.affine(
                    image,
                    angle=angle,
                    translate=translate,
                    scale=scale,
                    shear=shear,
                    interpolation=TF.InterpolationMode.BILINEAR,
                    fill=[0],
                )
                mask = TF.affine(
                    mask,
                    angle=angle,
                    translate=translate,
                    scale=scale,
                    shear=shear,
                    interpolation=TF.InterpolationMode.NEAREST,
                    fill=[0],
                )

            if np.random.random() < 0.7:
                image = TF.adjust_brightness(image, np.random.uniform(0.85, 1.15))
                image = TF.adjust_contrast(image, np.random.uniform(0.85, 1.15))
                if self.allow_color_jitter:
                    image = TF.adjust_saturation(image, np.random.uniform(0.9, 1.1))
                    image = TF.adjust_hue(image, np.random.uniform(-0.02, 0.02))

            if np.random.random() < 0.1:
                image = TF.gaussian_blur(image, kernel_size=[3, 3])

        image = TF.normalize(image, mean=IMAGENET_MEAN, std=IMAGENET_STD)
        return image, mask


def _locate_dirs(data_dir):
    """
    Find sibling folders holding images and masks across Kvasir-SEG, ISIC, and VinDr-CXR:
    - ``images/`` + ``masks/`` (or ``img/`` + ``mask/`` / ``labels/``)
    - ISIC folders like ``*Input*`` + ``*GroundTruth*`` / ``*Segmentation*``
    Falls back to ``(data_dir, data_dir)`` for flat directories.
    """
    if os.path.isdir(data_dir):
        for dirpath, dirnames, _ in os.walk(data_dir):
            # Ignore hidden folders and macOS __MACOSX artifacts
            dirnames[:] = [
                d for d in sorted(dirnames) if not d.startswith(".") and d != "__MACOSX"
            ]
            lowered = {d.lower(): d for d in dirnames}

            # Standard names
            img_keys = ("images", "image", "imgs", "img")
            msk_keys = ("masks", "mask", "labels", "label", "ground_truth", "groundtruth")
            found_img = next((lowered[k] for k in img_keys if k in lowered), None)
            found_msk = next((lowered[k] for k in msk_keys if k in lowered), None)
            if found_img and found_msk:
                return (
                    os.path.join(dirpath, found_img),
                    os.path.join(dirpath, found_msk),
                )

            # ISIC official naming: ISIC2018_Task1-2_Training_Input & ISIC2018_Task1_Training_GroundTruth
            isic_img = next((orig for low, orig in lowered.items() if "input" in low), None)
            isic_msk = next(
                (orig for low, orig in lowered.items() if "groundtruth" in low or "segmentation" in low),
                None,
            )
            if isic_img and isic_msk:
                return (
                    os.path.join(dirpath, isic_img),
                    os.path.join(dirpath, isic_msk),
                )

    return str(data_dir), str(data_dir)


def find_image_mask_pairs(data_dir):
    """
    Pair images with masks across sub-folders or single-folder layouts.
    Supports suffixes: exact match, ``_mask``, ``_segmentation``, ``_gt``, ``_label``.
    """
    valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    images_dir, masks_dir = _locate_dirs(data_dir)

    all_images = []
    for ext in valid_exts:
        all_images.extend(glob.glob(os.path.join(images_dir, ext)))
        all_images.extend(glob.glob(os.path.join(images_dir, ext.upper())))
    all_images = sorted(set(all_images))

    mask_markers = ("_mask", "_segmentation", "_gt", "_label")
    image_files = [
        f
        for f in all_images
        if not Path(f).name.startswith("._")
        and not any(m in Path(f).stem.lower() for m in mask_markers)
    ]

    # Index masks by filename for O(1) lookup (fast even on large ISIC / VinDr datasets)
    mask_lookup = {}
    if os.path.isdir(masks_dir):
        for fname in os.listdir(masks_dir):
            if not fname.startswith("._"):
                mask_lookup[fname.lower()] = os.path.join(masks_dir, fname)

    paired_images, paired_masks = [], []
    suffixes = ("", "_mask", "_segmentation", "_gt", "_label")
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    for img_path in image_files:
        stem = Path(img_path).stem.lower()
        for suf in suffixes:
            matched = False
            for ext in exts:
                candidate_key = f"{stem}{suf}{ext}"
                mask_path = mask_lookup.get(candidate_key)
                if mask_path and os.path.abspath(mask_path) != os.path.abspath(img_path):
                    paired_images.append(img_path)
                    paired_masks.append(mask_path)
                    matched = True
                    break
            if matched:
                break

    return paired_images, paired_masks


def download_dataset(data_dir, dataset="kvasir", url=None):
    """Download and extract a supported dataset into ``data_dir`` if a public URL exists."""
    canonical = normalize_dataset_name(dataset)
    cfg = DATASET_CONFIGS[canonical]
    target_url = url or cfg["url"]

    if not target_url:
        raise RuntimeError(
            f"Automatic download is not available for '{canonical}'.\n"
            + cfg["manual_hint"].format(data_dir=data_dir)
        )

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / cfg["zip_name"]

    print(f"Downloading {canonical} from {target_url} ...")
    request = urllib.request.Request(target_url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with (
            urllib.request.urlopen(request, timeout=120, context=context) as response,
            open(zip_path, "wb") as out,
        ):
            shutil.copyfileobj(response, out)
    except OSError as e:
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {canonical} ({e}).\n"
            + cfg["manual_hint"].format(data_dir=data_dir)
        ) from e

    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file from {target_url} is not a valid zip (may require Kaggle auth).\n"
            + cfg["manual_hint"].format(data_dir=data_dir)
        )

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir)
    zip_path.unlink()
    print(f"Extracted {canonical} to {data_dir}")


def ensure_dataset(data_dir, download=True, dataset="kvasir"):
    """Ensure ``data_dir`` holds image/mask pairs for ``dataset``."""
    canonical = normalize_dataset_name(dataset)
    cfg = DATASET_CONFIGS[canonical]

    if find_image_mask_pairs(data_dir)[0]:
        return
    if not download:
        raise FileNotFoundError(
            f"No image/mask pairs found in '{data_dir}' for '{canonical}' and download=False.\n"
            + cfg["manual_hint"].format(data_dir=data_dir)
        )
    print(f"No image/mask pairs found in '{data_dir}' for '{canonical}'.")
    download_dataset(data_dir, dataset=canonical)
    if not find_image_mask_pairs(data_dir)[0]:
        raise FileNotFoundError(
            f"Extracted '{canonical}' into '{data_dir}' but found no matching image/mask pairs.\n"
            + cfg["manual_hint"].format(data_dir=data_dir)
        )


def split_indices(n, val_ratio, test_ratio, seed=123):
    """Deterministic train / val / test index split."""
    rng = np.random.default_rng(seed)
    indices = list(range(n))
    rng.shuffle(indices)

    n_val = int(n * val_ratio)
    n_test = int(n * test_ratio)
    if val_ratio > 0 and n_val == 0 and n >= 3:
        n_val = 1
    if test_ratio > 0 and n_test == 0 and n >= 3:
        n_test = 1
    n_train = n - n_val - n_test

    return (
        indices[:n_train],
        indices[n_train : n_train + n_val],
        indices[n_train + n_val :],
    )


def pair_index_digest(image_paths, mask_paths, data_dir):
    """Return a stable digest of the paired file index, using paths relative to data_dir."""
    root = Path(data_dir).resolve()
    pairs = sorted(
        (
            Path(image).resolve().relative_to(root).as_posix(),
            Path(mask).resolve().relative_to(root).as_posix(),
        )
        for image, mask in zip(image_paths, mask_paths)
    )
    payload = json.dumps(pairs, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _manifest_dataset(manifest_path, data_dir, train_fraction):
    """Load and validate the fixed split manifest used by data-efficiency runs."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = Path.cwd() / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(data_dir).resolve()

    images, masks = find_image_mask_pairs(data_dir)
    if not images:
        raise FileNotFoundError(f"No image/mask pairs found in '{data_dir}'.")
    current_digest = pair_index_digest(images, masks, data_dir)
    if manifest.get("pair_index_sha256") != current_digest:
        raise ValueError(
            "The local image/mask pair index differs from the split manifest. "
            "Regenerate and review the manifest before training."
        )

    try:
        fraction = float(train_fraction)
    except (TypeError, ValueError) as exc:
        raise ValueError("train_fraction must be a number in (0, 1].") from exc
    if not 0.0 < fraction <= 1.0:
        raise ValueError("train_fraction must be greater than 0 and at most 1.")

    train_order = manifest.get("train_order")
    train_100 = manifest.get("train_100")
    validation = manifest.get("validation")
    test = manifest.get("test")
    if not all(isinstance(rows, list) for rows in (train_order, train_100, validation, test)):
        raise ValueError("Split manifest is missing train_order/train_100/validation/test lists.")
    train_keys = {(row["image"], row["mask"]) for row in train_order}
    if train_keys != {(row["image"], row["mask"]) for row in train_100}:
        raise ValueError("train_order and train_100 do not contain the same samples.")
    n_train = int(len(train_order) * fraction)
    if n_train < 1:
        raise ValueError("train_fraction selects no training samples.")
    selected_train = train_order[:n_train]

    split_rows = [selected_train, validation, test]
    split_keys = []
    for rows in split_rows:
        keys = [(row["image"], row["mask"]) for row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("A split contains duplicate image/mask pairs.")
        split_keys.append(set(keys))
    if any(split_keys[i] & split_keys[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("Training, validation, and test samples overlap.")

    def resolve(rows):
        image_paths, mask_paths = [], []
        for row in rows:
            for key in ("image", "mask"):
                rel = Path(row[key])
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Manifest path must be relative to data_dir: {row[key]}")
            image = (root / row["image"]).resolve()
            mask = (root / row["mask"]).resolve()
            if not image.is_relative_to(root) or not mask.is_relative_to(root):
                raise ValueError("Manifest paths must stay inside data_dir.")
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f"Missing manifest pair: {image} | {mask}")
            image_paths.append(str(image))
            mask_paths.append(str(mask))
        return image_paths, mask_paths

    train_paths = resolve(selected_train)
    valid_paths = resolve(validation)
    test_paths = resolve(test)
    return train_paths, valid_paths, test_paths


def build_datasets(
    data_dir=None,
    img_size=(256, 256),
    val_ratio=0.1,
    test_ratio=0.1,
    seed=123,
    download=True,
    dataset="kvasir",
    split_manifest=None,
    train_fraction=1.0,
):
    """Build train / val / test datasets for ``dataset`` ('kvasir', 'isic', or 'vindr-cxr')."""
    canonical = normalize_dataset_name(dataset)
    cfg = DATASET_CONFIGS[canonical]
    resolved_dir = resolve_data_dir(data_dir, canonical)

    if split_manifest:
        train_paths, valid_paths, test_paths = _manifest_dataset(
            split_manifest, resolved_dir, train_fraction
        )
    else:
        ensure_dataset(resolved_dir, download=download, dataset=canonical)
        image_paths, mask_paths = find_image_mask_pairs(resolved_dir)

        train_idx, val_idx, test_idx = split_indices(
            len(image_paths), val_ratio, test_ratio, seed
        )
        train_paths = ([image_paths[i] for i in train_idx], [mask_paths[i] for i in train_idx])
        valid_paths = ([image_paths[i] for i in val_idx], [mask_paths[i] for i in val_idx])
        test_paths = ([image_paths[i] for i in test_idx], [mask_paths[i] for i in test_idx])

    def make(paths, augment):
        image_list, mask_list = paths
        return MedicalSegmentationDataset(
            image_list,
            mask_list,
            img_size=img_size,
            augment=augment,
            allow_vflip=cfg["allow_vflip"],
            allow_color_jitter=cfg["allow_color_jitter"],
        )

    return make(train_paths, True), make(valid_paths, False), make(test_paths, False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Prepare medical segmentation dataset (kvasir, isic, vindr-cxr)"
    )
    parser.add_argument(
        "--dataset",
        default="kvasir",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset name: kvasir, isic, or vindr-cxr",
    )
    parser.add_argument(
        "--dir",
        default=None,
        help="Target data directory (defaults to data/<dataset>)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Only verify local files without downloading",
    )
    args = parser.parse_args()

    target_dir = resolve_data_dir(args.dir, args.dataset)
    ensure_dataset(target_dir, download=not args.no_download, dataset=args.dataset)
    pairs = find_image_mask_pairs(target_dir)[0]
    print(f"[{args.dataset}] {len(pairs)} image/mask pairs ready in '{target_dir}'")
