import os

# Transformers 5.x may fetch optional executable kernels from the Hub during
# mode switches. Keep training on the reference PyTorch implementations unless
# the environment explicitly opts in to Hub kernels.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse
import collections
import random
import sys
import time

import numpy as np
import torch
from torch import optim

from data_loader import MedicalDataLoader
from model import build_loss, build_model, dice_coeff, iou_score
from parse_config import ConfigParser
from trainer import Trainer
from utils import prepare_device, write_json

try:  # wandb is optional: only needed when use_wandb / sweep are enabled
    import wandb
except ImportError:  # pragma: no cover
    wandb = None

SEED = 123
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False


def _is_encoder_param(name: str) -> bool:
    clean = name.removeprefix("module.")
    return "encoder" in clean or clean.startswith(
        ("layer1.", "layer2.", "layer3.", "layer4.")
    )


def build_optimizer(model, cfg, arch_cfg=None):
    """AdamW with no weight decay on biases/norms and lower LR on pretrained encoders."""
    arch_cfg = arch_cfg or {}
    use_diff_lr = (
        bool(arch_cfg.get("pretrained", True))
        and arch_cfg.get("model_type", "scratch").lower() != "scratch"
    )
    base_lr = cfg["lr"]
    encoder_lr = base_lr * cfg.get("encoder_lr_scale", 0.1) if use_diff_lr else base_lr

    enc_decay, enc_no_decay = [], []
    dec_decay, dec_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = param.ndim <= 1 or "bias" in name or "norm" in name or "bn" in name
        if _is_encoder_param(name):
            (enc_no_decay if no_decay else enc_decay).append(param)
        else:
            (dec_no_decay if no_decay else dec_decay).append(param)

    groups = []
    if enc_decay:
        groups.append(
            {"params": enc_decay, "lr": encoder_lr, "weight_decay": cfg["weight_decay"]}
        )
    if enc_no_decay:
        groups.append({"params": enc_no_decay, "lr": encoder_lr, "weight_decay": 0.0})
    if dec_decay:
        groups.append(
            {"params": dec_decay, "lr": base_lr, "weight_decay": cfg["weight_decay"]}
        )
    if dec_no_decay:
        groups.append({"params": dec_no_decay, "lr": base_lr, "weight_decay": 0.0})

    use_fused = bool(cfg.get("fused", False)) and torch.cuda.is_available()
    return optim.AdamW(
        groups,
        lr=base_lr,
        amsgrad=cfg.get("amsgrad", False),
        fused=use_fused,
    )


def build_scheduler(optimizer, config, steps_per_epoch=None, cli_lr_overridden=False):
    sched_cfg = dict(config["lr_scheduler"])
    base_lr = config["optimizer"]["lr"]
    peak_lr = base_lr if cli_lr_overridden else sched_cfg.get("max_lr", base_lr)
    # Preserve encoder/decoder LR ratios while honoring CLI --lr overrides
    sched_cfg["max_lr"] = [
        peak_lr * (group["lr"] / base_lr) for group in optimizer.param_groups
    ]
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        epochs=config["trainer"]["epochs"],
        steps_per_epoch=steps_per_epoch,
        **sched_cfg,
    )


def _has_cli_flag(argv, *flags) -> bool:
    flag_set = set(flags)
    return any(arg.split("=", 1)[0] in flag_set for arg in argv)


def main(
    config,
    cli_lr_overridden=False,
    cli_dataset_overridden=False,
    cli_data_dir_overridden=False,
):
    logger = config.get_logger("train")
    if config["use_wandb"] and wandb is None:
        raise RuntimeError(
            "use_wandb is true but wandb is not installed (uv sync / pip install wandb)"
        )

    if config["use_wandb"] and config["sweep"]:
        wandb.init(project=config["name"], config=config.config)
        for key, value in wandb.config.items():
            if "." in key:
                # e.g. "optimizer.lr" -> config["optimizer"]["lr"]
                section, param = key.split(".", 1)
                if section in config.config:
                    config.config[section][param] = value
            else:
                config.config[key] = value
        if (
            "data_loader.dataset" in wandb.config
            and "data_loader.data_dir" not in wandb.config
        ):
            config.config["data_loader"]["data_dir"] = None

    dl_cfg = dict(config["data_loader"])
    # If --dataset was passed via CLI without --data_dir, ignore the hardcoded
    # data_dir in config.json so MedicalDataLoader uses the new dataset's default folder.
    if cli_dataset_overridden and not cli_data_dir_overridden:
        dl_cfg["data_dir"] = None

    # regular (map-style) dataset -> the loader can shuffle on its own
    data_loader = MedicalDataLoader(seed=SEED, **dl_cfg)
    valid_data_loader = data_loader.split_validation()
    test_data_loader = data_loader.split_test()

    # Sync resolved dataset & data_dir back into config and persist for reproducibility
    config.config["data_loader"]["dataset"] = data_loader.dataset_name
    config.config["data_loader"]["data_dir"] = data_loader.data_dir
    write_json(config.config, config.save_dir / "config.json")

    logger.info(f"configuration: {config.config}")
    logger.info(
        f"dataset={data_loader.dataset_name} "
        f"data_dir={data_loader.data_dir} "
        f"train={len(data_loader.dataset)} "
        f"val={len(valid_data_loader.dataset) if valid_data_loader else 0} "
        f"test={len(test_data_loader.dataset) if test_data_loader else 0}"
    )

    model = build_model(**config["arch"])
    logger.info(model)
    device, device_ids = prepare_device(config["n_gpu"])
    model = model.to(device)
    if len(device_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=device_ids)

    criterion = build_loss(config["loss"]).to(device)
    metrics = [dice_coeff, iou_score]

    optimizer = build_optimizer(model, config["optimizer"], arch_cfg=config["arch"])
    logger.info("Optimizer parameter groups:")
    for i, group in enumerate(optimizer.param_groups):
        num_params = sum(p.numel() for p in group["params"])
        logger.info(
            f"Group {i}: "
            f"lr={group['lr']:.8g}, "
            f"weight_decay={group['weight_decay']}, "
            f"parameters={num_params:,}"
        )

    lr_scheduler = build_scheduler(
        optimizer,
        config,
        steps_per_epoch=len(data_loader),
        cli_lr_overridden=cli_lr_overridden,
    )

    trainer = Trainer(
        model,
        criterion,
        metrics,
        optimizer,
        config=config,
        device=device,
        data_loader=data_loader,
        valid_data_loader=valid_data_loader,
        lr_scheduler=lr_scheduler,
    )
    train_started = time.perf_counter()
    trainer.train()
    training_time_seconds = time.perf_counter() - train_started

    best_ckpt = config.save_dir / "model_best.pth"
    best_checkpoint = None
    if best_ckpt.exists():
        saved = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        best_checkpoint = {
            key: saved[key]
            for key in ("state_dict", "epoch", "monitor_best")
            if key in saved
        }
        del saved
    run_summary = {
        "experiment_id": config.config.get("experiment_id"),
        "run_id": config.config.get("run_id"),
        "model_type": config["arch"].get("model_type"),
        "train_fraction": config["data_loader"].get("train_fraction", 1.0),
        "train_samples": len(data_loader.dataset),
        "validation_samples": len(valid_data_loader.dataset) if valid_data_loader else 0,
        "test_samples": len(test_data_loader.dataset) if test_data_loader else 0,
        "optimizer_steps": trainer.global_train_step,
        "epochs_completed": len(trainer.history),
        "best_epoch": best_checkpoint.get("epoch") if best_checkpoint else None,
        "best_validation_metric": best_checkpoint.get("monitor_best") if best_checkpoint else None,
        "training_time_seconds": training_time_seconds,
        "number_of_parameters": sum(p.numel() for p in trainer._unwrapped_model().parameters()),
    }

    if test_data_loader is not None:
        if best_checkpoint is not None:
            trainer._unwrapped_model().load_state_dict(best_checkpoint["state_dict"])
            logger.info(f"Loaded best checkpoint from {best_ckpt}")

        model.eval()
        total_loss = 0.0
        total_samples = 0
        total_metrics = {m.__name__: 0.0 for m in metrics}

        with torch.no_grad():
            for data, target in test_data_loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)

                output = model(data)
                loss = criterion(output.float(), target)

                batch_size = data.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                for metric in metrics:
                    total_metrics[metric.__name__] += (
                        metric(output.float(), target) * batch_size
                    )

        total_samples = max(total_samples, 1)
        test_log = {"test_loss": total_loss / total_samples}
        for name, value in total_metrics.items():
            test_log[f"test_{name}"] = value / total_samples

        logger.info(f"Test evaluation results: {test_log}")
        run_summary.update(test_log)
        if wandb is not None and wandb.run is not None:
            wandb.log(test_log)

    write_json(run_summary, config.save_dir / "run_summary.json")
    if wandb is not None and wandb.run is not None:
        wandb.run.summary.update(run_summary)

    if wandb is not None and wandb.run is not None:
        try:
            wandb.finish(exit_code=0)
        except Exception as e:
            print(e)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="PyTorch Template")
    args.add_argument(
        "-c",
        "--config",
        default="./config.json",
        type=str,
        help="config file path (default: ./config.json)",
    )
    args.add_argument(
        "-r",
        "--resume",
        default=None,
        type=str,
        help="path to latest checkpoint (default: None)",
    )
    args.add_argument(
        "-d",
        "--device",
        default=None,
        type=str,
        help="indices of GPUs to enable (default: all)",
    )

    # custom cli options to modify configuration from default values given in json file.
    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options = [
        CustomArgs(["--lr", "--learning_rate"], type=float, target="optimizer;lr"),
        CustomArgs(["--bs", "--batch_size"], type=int, target="data_loader;batch_size"),
        CustomArgs(["--model", "--model_type"], type=str, target="arch;model_type"),
        CustomArgs(["--backbone"], type=str, target="arch;backbone"),
        CustomArgs(["--segformer_name"], type=str, target="arch;segformer_name"),
        CustomArgs(["--dataset"], type=str, target="data_loader;dataset"),
        CustomArgs(["--data_dir"], type=str, target="data_loader;data_dir"),
    ]

    cli_lr_overridden = _has_cli_flag(sys.argv[1:], "--lr", "--learning_rate")
    cli_dataset_overridden = _has_cli_flag(sys.argv[1:], "--dataset")
    cli_data_dir_overridden = _has_cli_flag(sys.argv[1:], "--data_dir")

    config = ConfigParser.from_args(args, options)
    main(
        config,
        cli_lr_overridden=cli_lr_overridden,
        cli_dataset_overridden=cli_dataset_overridden,
        cli_data_dir_overridden=cli_data_dir_overridden,
    )
