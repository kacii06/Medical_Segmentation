import torch
from torch.utils.data import DataLoader

from .dataset import build_datasets, normalize_dataset_name, resolve_data_dir


class MedicalDataLoader(DataLoader):
    """
    Training DataLoader over a regular (map-style) dataset supporting
    ``kvasir``, ``isic``, and ``vindr-cxr``.
    """

    def __init__(
        self,
        data_dir=None,
        batch_size=8,
        num_workers=0,
        img_size=256,
        validation_split=0.1,
        test_split=0.1,
        seed=123,
        collate_fn=None,
        download=True,
        dataset="kvasir",
        split_manifest=None,
        train_fraction=1.0,
    ):
        self.dataset_name = normalize_dataset_name(dataset)
        self.data_dir = resolve_data_dir(data_dir, self.dataset_name)

        img_size = (
            (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        )
        train_ds, valid_ds, test_ds = build_datasets(
            data_dir=self.data_dir,
            img_size=img_size,
            val_ratio=validation_split,
            test_ratio=test_split,
            seed=seed,
            download=download,
            dataset=self.dataset_name,
            split_manifest=split_manifest,
            train_fraction=train_fraction,
        )
        self.n_samples = len(train_ds)
        self.img_size = img_size

        pin = torch.cuda.is_available()
        persistent = num_workers > 0
        generator = torch.Generator()
        generator.manual_seed(seed)

        super().__init__(
            dataset=train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
            persistent_workers=persistent,
            generator=generator,
        )

        eval_kwargs = dict(
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin,
            persistent_workers=persistent,
        )
        self.valid_loader = (
            DataLoader(valid_ds, **eval_kwargs) if len(valid_ds) else None
        )
        self.test_loader = DataLoader(test_ds, **eval_kwargs) if len(test_ds) else None

    def split_validation(self):
        return self.valid_loader

    def split_test(self):
        return self.test_loader
