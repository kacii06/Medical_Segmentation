"""Build data-efficiency tables, figures, and a result-grounded Vietnamese report."""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "U-Net scratch": "#2878B5",
    "U-Net pretrained": "#E07A1F",
    "SegFormer": "#2E8B57",
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _ratio(num, den):
    return 100.0 * num / den if den not in (None, 0) else None


def _plot(rows, histories, figures_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures_dir.mkdir(parents=True, exist_ok=True)
    groups = list(COLORS)
    comparison_rows = [row for row in rows if row.get("training_complete", True)]

    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(figures_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(figures_dir / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    for metric, title, ylabel, stem in (
        ("test_dice", "Data Efficiency: Test Dice", "Test Dice", "figure1_test_dice"),
        ("test_iou", "Data Efficiency: Test IoU", "Test IoU", "figure2_test_iou"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for variant in groups:
            data = sorted(
                [row for row in comparison_rows if row["variant"] == variant and row.get(metric) is not None],
                key=lambda row: row["train_fraction"],
            )
            if data:
                ax.plot(
                    [row["train_fraction"] * 100 for row in data],
                    [row[metric] for row in data],
                    marker="o",
                    linewidth=2,
                    color=COLORS[variant],
                    label=variant,
                )
        ax.set(title=title, xlabel="Training data (%)", ylabel=ylabel, xticks=[33, 66, 100])
        ax.grid(alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
        save(fig, stem)

    for metric, title, ylabel, stem in (
        ("relative_drop_dice_pct", "Relative Dice Performance Drop", "Relative drop (%)", "figure3_relative_dice_drop"),
        ("dice_retention_pct", "Test Dice Retention", "Retention (%)", "figure4_dice_retention"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        subset_rows = [row for row in comparison_rows if row["train_fraction"] < 1.0]
        x = np.arange(2)
        width = 0.24
        if not subset_rows:
            ax.text(
                0.5,
                0.5,
                "No 33% or 66% runs evaluated yet",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color="#555555",
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            for group_idx, variant in enumerate(groups):
                values = []
                for fraction in (0.33, 0.66):
                    match = next(
                        (row for row in subset_rows if row["variant"] == variant and math.isclose(row["train_fraction"], fraction)),
                        None,
                    )
                    values.append(match.get(metric) if match else None)
                valid = [(i, v) for i, v in enumerate(values) if v is not None]
                if valid:
                    ax.bar(
                        [x[i] + (group_idx - 1) * width for i, _ in valid],
                        [v for _, v in valid],
                        width,
                        color=COLORS[variant],
                        label=variant,
                    )
        ax.set(title=title, xlabel="Training data (%)", ylabel=ylabel, xticks=x, xticklabels=["33%", "66%"])
        ax.grid(axis="y", alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
        save(fig, stem)

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for variant in groups:
        for fraction in (0.33, 0.66, 1.0):
            history = histories.get((variant, fraction))
            if not history:
                continue
            epochs = [item.get("epoch") for item in history if item.get("val_dice_coeff") is not None]
            scores = [item["val_dice_coeff"] for item in history if item.get("val_dice_coeff") is not None]
            ax.plot(
                epochs,
                scores,
                color=COLORS[variant],
                linestyle={0.33: ":", 0.66: "--", 1.0: "-"}[fraction],
                linewidth=1.8,
                label=f"{variant} {int(fraction * 100)}%",
            )
    ax.set(title="Validation Dice Convergence", xlabel="Epoch", ylabel="Validation Dice")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, ncol=2)
    save(fig, "figure5_validation_convergence")


def _report(rows, manifest, output_path):
    complete = []
    by_variant = {}
    for row in rows:
        if not row.get("training_complete", True):
            continue
        by_variant.setdefault(row["variant"], {})[round(row["train_fraction"], 2)] = row
    for variant, values in by_variant.items():
        if all(f in values for f in (0.33, 0.66, 1.0)):
            complete.append((variant, values))

    lines = [
        "# Phân tích hiệu quả dữ liệu huấn luyện",
        "",
        f"Split: {manifest['counts']['train_33']} / {manifest['counts']['train_66']} / {manifest['counts']['train_100']} ảnh train; "
        f"validation={manifest['counts']['validation']}, test={manifest['counts']['test']}.",
        "",
        "## Kết quả đo được",
        "",
        "Các giá trị dưới đây được tính từ checkpoint thực tế trên cùng test manifest. Không có giá trị nào được nội suy.",
        "",
    ]
    if not rows:
        lines.append("Chưa có kết quả đánh giá nào để phân tích.")
    else:
        lines.extend(
            [
                "| Model variant | Train | Samples | Test Dice | Test IoU | Best epoch | Optimizer steps | Params | Train time (s) | Train status |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in sorted(rows, key=lambda item: (item["variant"], item["train_fraction"])):
            value = lambda key: "—" if row.get(key) is None else f"{row[key]:.4f}" if isinstance(row[key], float) else str(row[key])
            lines.append(
                f"| {row['variant']} | {row['train_fraction']:.0%} | {row['train_samples']} | "
                f"{value('test_dice')} | {value('test_iou')} | {value('best_epoch')} | "
                f"{value('optimizer_steps')} | {value('number_of_parameters')} | {value('training_time_seconds')} | "
                f"{row.get('training_status', 'complete')} |"
            )

    lines.extend(["", "## So sánh data efficiency", ""])
    partial = [row for row in rows if not row.get("training_complete", True)]
    if partial:
        lines.append(
            "Các checkpoint của lượt chưa hoàn tất được giữ lại để tham khảo, nhưng không đưa vào biểu đồ hay kết luận so sánh."
        )
        lines.append("")
        for row in partial:
            lines.append(
                f"- {row['experiment_id']} ({row['variant']} {row['train_fraction']:.0%}): "
                f"đã đánh giá checkpoint tốt nhất sau {row.get('epochs_completed') or 'không rõ'} epoch; "
                "lượt train bị gián đoạn trước khi hoàn tất."
            )
        lines.append("")
    if not complete:
        lines.append("Chưa đủ checkpoint cho cả 33%, 66% và 100% của cùng một model variant để kết luận.")
        if not any(row["train_fraction"] < 1.0 for row in rows):
            lines.append(
                "Hiện chỉ có baseline 100%. Sáu run DE01–DE06 chưa hoàn tất; các lượt DE01 bị dừng trước khi hoàn thành epoch 1 và không được đưa vào metrics. Xem `reports/run_attempts.json`."
            )
    else:
        at_33 = [(variant, values[0.33]["test_dice"]) for variant, values in complete]
        lines.append(
            "Dice cao nhất ở 33%: **{}** ({:.4f}).".format(*max(at_33, key=lambda x: x[1]))
        )
        retention = [
            (variant, _ratio(values[0.33]["test_dice"], values[1.0]["test_dice"]))
            for variant, values in complete
        ]
        lines.append(
            "Retention Dice cao nhất ở 33%: **{}** ({:.2f}%).".format(
                *max(retention, key=lambda x: x[1])
            )
        )
        lines.append("")
        lines.append("| Model variant | Dice drop 33% | Dice drop 66% | Retention 33% | Retention 66% |")
        lines.append("|---|---:|---:|---:|---:|")
        for variant, values in complete:
            cols = []
            for fraction in (0.33, 0.66):
                baseline = values[1.0]["test_dice"]
                subset = values[fraction]["test_dice"]
                cols.extend([f"{baseline - subset:.4f}", f"{_ratio(subset, baseline):.2f}%"])
            lines.append(f"| {variant} | {cols[0]} | {cols[2]} | {cols[1]} | {cols[3]} |")

    lines.extend(
        [
            "",
            "## Diễn giải và giới hạn",
            "",
            "- U-Net scratch và U-Net pretrained là hai model variant; khác biệt giữa chúng gồm cả khởi tạo pretrained, không chỉ kiến trúc.",
            "- SegFormer dùng MiT-B0 pretrained theo cấu hình baseline. So sánh giữa các variant không cô lập riêng ảnh hưởng của kiến trúc khỏi pretrained initialization.",
            "- Mỗi cấu hình dùng một seed. Kết quả mô tả run này, không chứng minh khác biệt có ý nghĩa thống kê.",
            "- Giữ cùng số epoch đồng nghĩa các tập train nhỏ có ít optimizer steps hơn mỗi epoch. Vì vậy kết quả phản ánh đồng thời lượng dữ liệu và tổng số lần cập nhật theo protocol này.",
            "- Split 100% được tái dựng từ code hiện tại với seed 123 và tỷ lệ 0.1/0.1. Checkpoint cũ không kèm manifest, nên chưa thể xác nhận độc lập split lịch sử. Các baseline được đánh giá lại trên test split tái dựng; nếu split train ban đầu khác, khả năng baseline từng thấy ảnh test không thể loại trừ.",
            "- Thời gian train của baseline cũ không có trong history/checkpoint và được để trống; không suy đoán thời gian đó.",
            "- Các run mới tắt torch.compile do môi trường Windows này không có Triton hoạt động và tắt TensorBoard vì package chưa cài. Kiến trúc, loss, optimizer và hyperparameters còn lại được clone từ config baseline.",
            "",
            "## Artifacts",
            "",
            "Metrics: `results/metrics/summary.csv` and `summary.json`. Per-image scores are in `results/metrics/per_image.csv`; figures are exported as 300-DPI PNG and PDF.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    results_root = ROOT / "results"
    eval_path = results_root / "metrics" / "evaluation.json"
    manifest = _read_json(ROOT / "splits" / "manifest.json")
    results = _read_json(eval_path).get("metrics", []) if eval_path.is_file() else []
    summary_path = results_root / "metrics" / "summary.csv"
    summary_json_path = results_root / "metrics" / "summary.json"
    figures_dir = results_root / "figures"
    report_path = results_root / "reports" / "data_efficiency_report_vi.md"
    artifacts = [summary_path, summary_json_path, report_path]
    if any(path.exists() for path in artifacts) and not args.overwrite:
        raise FileExistsError("Summary output exists; use --overwrite to regenerate derived artifacts.")

    baselines = {row["variant"]: row for row in results if row["train_fraction"] == 1.0}
    for row in results:
        base = baselines.get(row["variant"])
        if row["train_fraction"] < 1.0 and base:
            for metric in ("dice", "iou"):
                subset = row[f"test_{metric}"]
                base_value = base[f"test_{metric}"]
                row[f"absolute_drop_{metric}"] = base_value - subset
                row[f"relative_drop_{metric}_pct"] = (
                    100.0 * (base_value - subset) / base_value if base_value else None
                )
                row[f"{metric}_retention_pct"] = 100.0 * subset / base_value if base_value else None
        else:
            row.setdefault("absolute_drop_dice", 0.0 if row["train_fraction"] == 1.0 else None)
            row.setdefault("relative_drop_dice_pct", 0.0 if row["train_fraction"] == 1.0 else None)
            row.setdefault("dice_retention_pct", 100.0 if row["train_fraction"] == 1.0 else None)
            row.setdefault("absolute_drop_iou", 0.0 if row["train_fraction"] == 1.0 else None)
            row.setdefault("relative_drop_iou_pct", 0.0 if row["train_fraction"] == 1.0 else None)
            row.setdefault("iou_retention_pct", 100.0 if row["train_fraction"] == 1.0 else None)

    metrics_dir = results_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(
        json.dumps(
            {
                "historical_split_verified": manifest["historical_split_verified"],
                "split_manifest": "splits/manifest.json",
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    columns = [
        "experiment_id", "variant", "train_fraction", "training_complete", "training_status", "train_samples", "test_samples",
        "test_dice", "test_iou", "test_loss", "best_epoch", "best_validation_dice",
        "training_time_seconds", "optimizer_steps", "optimizer_steps_source", "epochs_completed", "number_of_parameters",
        "absolute_drop_dice", "relative_drop_dice_pct", "dice_retention_pct",
        "absolute_drop_iou", "relative_drop_iou_pct", "iou_retention_pct", "checkpoint",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    histories = {}
    history_paths = {
        "U-Net scratch": {1.0: ROOT / "checkpoint/scratch_kvasir_1209_071134/history.json"},
        "U-Net pretrained": {1.0: ROOT / "checkpoint/pretrained_kvasir_1209_075901/history.json"},
        "SegFormer": {1.0: ROOT / "checkpoint/segformer_kvasir_1209_081903/history.json"},
    }
    project_root = ROOT / "checkpoint" / "data_efficiency" / "models" / "medseg-vuhaianh-20261214"
    for path in project_root.glob("DE*/history.json"):
        config_path = path.parent / "config.json"
        config = _read_json(config_path)
        variant = {
            "scratch": "U-Net scratch", "pretrained": "U-Net pretrained", "segformer": "SegFormer"
        }[config["arch"]["model_type"]]
        history_paths.setdefault(variant, {})[float(config["data_loader"]["train_fraction"])] = path
    for variant, fractions in history_paths.items():
        for fraction, path in fractions.items():
            if path.is_file():
                histories[(variant, fraction)] = _read_json(path)

    _plot(results, histories, figures_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _report(results, manifest, report_path)
    print(f"Wrote {summary_path.relative_to(ROOT)}")
    print(f"Wrote figures under {figures_dir.relative_to(ROOT)}")
    print(f"Wrote {report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
