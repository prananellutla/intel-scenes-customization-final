"""Generate six-model visualizations and fine-tuned ResNet18 error analysis.

Run from the repository root after training/evaluation artifacts exist:
    python visualize_error_analysis.py --data_dir data

Expected inputs:
    artifacts/checkpoints/<experiment>.pth
    artifacts/checkpoints/<experiment>_history.csv
    data/seg_test/<class_name>/*.jpg

The script does not train models. It reloads the saved checkpoints and evaluates
those checkpoints against the test set to generate plots and analysis files.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps, ImageDraw
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

from src.data import build_dataloaders
from src.models import build_model, count_parameters


EXPERIMENTS = {
    "baseline": {"model_name": "baseline", "kwargs": {}},
    "augmented": {"model_name": "augmented", "kwargs": {}},
    "custom_swish": {"model_name": "custom", "kwargs": {"activation": "swish"}},
    "custom_hardswish": {"model_name": "custom", "kwargs": {"activation": "hardswish"}},
    "resnet18_frozen": {
        "model_name": "transfer",
        "kwargs": {"backbone": "resnet18", "freeze_backbone": True, "pretrained": False},
    },
    "resnet18_finetuned": {
        "model_name": "transfer",
        "kwargs": {"backbone": "resnet18", "freeze_backbone": False, "pretrained": False},
    },
}


def load_checkpoint(path: Path, model: torch.nn.Module, device: torch.device) -> None:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # Compatibility with older PyTorch versions
        checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    model.load_state_dict(state)


def get_test_file_paths(data_dir: Path, class_names: list[str]) -> list[str]:
    """Return ImageFolder ordering, matching the non-shuffled test DataLoader."""
    from torchvision.datasets import ImageFolder
    from torchvision import transforms
    try:
        from src.data import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
    except ModuleNotFoundError:
        from data import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE

    test_ds = ImageFolder(
        data_dir / "seg_test",
        transform=transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
    )
    if test_ds.classes != class_names:
        raise ValueError(f"Test class order mismatch: {test_ds.classes} != {class_names}")
    return [str(path) for path, _ in test_ds.samples]


def save_history_plots(history_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    history_rows = []
    for name in EXPERIMENTS:
        path = history_dir / f"{name}_history.csv"
        if not path.exists():
            print(f"[WARN] History CSV not found; skipping curves: {path}")
            continue
        df = pd.read_csv(path)
        df["model"] = name
        history_rows.append(df)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train loss")
        axes[0].plot(df["epoch"], df["val_loss"], marker="o", label="Validation loss")
        axes[0].set(title=f"{name}: loss", xlabel="Epoch", ylabel="Loss")
        axes[0].legend(); axes[0].grid(alpha=0.25)

        val_acc_col = "val_top1_accuracy" if "val_top1_accuracy" in df else "val_accuracy"
        axes[1].plot(df["epoch"], df[val_acc_col], marker="o", label="Validation accuracy")
        axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", label="Validation Macro-F1")
        axes[1].set(title=f"{name}: validation metrics", xlabel="Epoch", ylabel="Score")
        axes[1].legend(); axes[1].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / f"{name}_training_curves.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    if history_rows:
        combined = pd.concat(history_rows, ignore_index=True)
        combined.to_csv(output_dir / "all_training_histories.csv", index=False)
        # Cross-model validation curves (epochs are comparable if schedules match).
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, df in combined.groupby("model"):
            ax.plot(df["epoch"], df["val_macro_f1"], marker="o", label=name)
        ax.set(title="Validation Macro-F1 across models", xlabel="Epoch", ylabel="Macro-F1")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(output_dir / "validation_macro_f1_comparison.png", dpi=180)
        plt.close(fig)


def evaluate_all(data_dir: Path, checkpoint_dir: Path, output_dir: Path, batch_size: int, num_workers: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, _, test_loader, class_names = build_dataloaders(
        data_dir=str(data_dir), batch_size=batch_size, num_workers=num_workers
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cm_dir = output_dir / "confusion_matrices"
    reports_dir = output_dir / "classification_reports"
    cm_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    predictions_by_model = {}
    y_true_all = None

    for name, config in EXPERIMENTS.items():
        ckpt_path = checkpoint_dir / f"{name}.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        model = build_model(config["model_name"], num_classes=6, **config["kwargs"]).to(device)
        load_checkpoint(ckpt_path, model, device)
        model.eval()

        y_true, y_pred = [], []
        total_loss, total_count = 0.0, 0
        criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels_device = labels.to(device, dtype=torch.long, non_blocking=True)
                logits = model(images)
                total_loss += criterion(logits, labels_device).item()
                total_count += labels.size(0)
                y_true.extend(labels.numpy().tolist())
                y_pred.extend(logits.argmax(1).cpu().numpy().tolist())

        if y_true_all is None:
            y_true_all = np.asarray(y_true)
        elif not np.array_equal(y_true_all, np.asarray(y_true)):
            raise RuntimeError("Test DataLoader order changed between model evaluations.")

        predictions_by_model[name] = np.asarray(y_pred)
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, macro_f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=list(range(6)), average="macro", zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))
        report = classification_report(
            y_true, y_pred, labels=list(range(6)), target_names=class_names,
            output_dict=True, zero_division=0,
        )
        pd.DataFrame(report).transpose().to_csv(reports_dir / f"{name}_report.csv")

        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
            ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d"
        )
        ax.set_title(f"{name} – Test Confusion Matrix")
        fig.tight_layout()
        fig.savefig(cm_dir / f"{name}_confusion_matrix.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

        all_rows.append({
            "model": name,
            "test_loss": total_loss / max(total_count, 1),
            "test_accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1,
            "total_parameters": count_parameters(model, trainable_only=False),
            "trainable_parameters": count_parameters(model, trainable_only=True),
            "checkpoint_size_MB": ckpt_path.stat().st_size / (1024 ** 2),
        })
        print(f"{name}: accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    results = pd.DataFrame(all_rows).sort_values("macro_f1", ascending=False)
    results.to_csv(output_dir / "model_comparison.csv", index=False)
    results.to_csv(output_dir / "test_results.csv", index=False)

    # Comparison charts for all six models.
    chart_specs = [
        ("test_accuracy", "Test accuracy", "Accuracy"),
        ("macro_f1", "Test Macro-F1", "Macro-F1"),
        ("test_loss", "Test loss", "Loss"),
        ("total_parameters", "Model parameter count", "Parameters"),
        ("checkpoint_size_MB", "Checkpoint size", "Size (MB)"),
    ]
    for column, title, ylabel in chart_specs:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_df = results.sort_values(column, ascending=(column == "test_loss"))
        ax.bar(plot_df["model"], plot_df[column])
        ax.set_title(title); ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout(); fig.savefig(output_dir / f"{column}_comparison.png", dpi=180)
        plt.close(fig)

    return class_names, test_loader, y_true_all, predictions_by_model, results


def save_best_model_error_analysis(data_dir: Path, class_names: list[str], y_true: np.ndarray,
                                   predictions: dict, output_dir: Path, max_images: int = 24):
    best_name = "resnet18_finetuned"
    y_pred = predictions[best_name]
    paths = get_test_file_paths(data_dir, class_names)
    if len(paths) != len(y_true):
        raise RuntimeError(f"Image path count ({len(paths)}) != test prediction count ({len(y_true)}).")

    output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(output_dir / "class_wise_metrics.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    pairs = []
    for true_idx in range(len(class_names)):
        for pred_idx in range(len(class_names)):
            if true_idx != pred_idx and cm[true_idx, pred_idx] > 0:
                pairs.append({
                    "actual_class": class_names[true_idx],
                    "predicted_class": class_names[pred_idx],
                    "count": int(cm[true_idx, pred_idx]),
                })
    pairs_df = pd.DataFrame(pairs).sort_values("count", ascending=False)
    pairs_df.to_csv(output_dir / "confusion_pairs.csv", index=False)

    mis_idx = np.where(y_true != y_pred)[0]
    mis_df = pd.DataFrame({
        "image_path": [paths[i] for i in mis_idx],
        "actual_class": [class_names[int(y_true[i])] for i in mis_idx],
        "predicted_class": [class_names[int(y_pred[i])] for i in mis_idx],
    })
    mis_df.to_csv(output_dir / "misclassified_images.csv", index=False)

    # Contact sheet of a deterministic sample of errors.
    sample_idx = mis_idx[:max_images]
    if len(sample_idx):
        thumb_w, thumb_h = 220, 190
        cols = 4
        rows = int(np.ceil(len(sample_idx) / cols))
        sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), "white")
        draw = ImageDraw.Draw(sheet)
        for slot, idx in enumerate(sample_idx):
            image = Image.open(paths[idx]).convert("RGB")
            image.thumbnail((thumb_w - 12, 135))
            x = (slot % cols) * thumb_w + (thumb_w - image.width) // 2
            y = (slot // cols) * thumb_h + 5
            sheet.paste(image, (x, y))
            caption = f"Actual: {class_names[int(y_true[idx])] }\nPred: {class_names[int(y_pred[idx])] }"
            draw.multiline_text(((slot % cols) * thumb_w + 8, (slot // cols) * thumb_h + 145),
                                caption, fill="black", spacing=3)
        sheet.save(output_dir / "misclassified_examples.png")

    # Best model class-wise recall chart.
    class_df = pd.DataFrame(report).transpose().iloc[:len(class_names)].copy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(class_names, class_df["recall"].astype(float))
    ax.set_ylim(0, 1.05); ax.set_ylabel("Recall"); ax.set_title("Fine-tuned ResNet18: class-wise recall")
    ax.tick_params(axis="x", rotation=30); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(output_dir / "class_wise_recall.png", dpi=180)
    plt.close(fig)

    print(f"Misclassified images: {len(mis_idx)} / {len(y_true)}")
    print("Top confusion pairs:")
    print(pairs_df.head(10).to_string(index=False) if len(pairs_df) else "None")


def generate_visualizations_and_error_analysis(
    data_dir="data",
    checkpoint_dir="artifacts/checkpoints",
    history_dir="artifacts/checkpoints",
    output_dir="artifacts/visualizations",
    error_dir="artifacts/error_analysis",
    batch_size=64,
    num_workers=2,
    max_misclassified=24,
):
    """Generate plots, test-set comparisons, and best-model error analysis.

    Call this function from a Colab notebook cell after the dataset, six
    checkpoints, and six training-history CSVs are available. It does not
    train or fine-tune any model. Paths are interpreted relative to the
    notebook's current working directory.
    """
    data_dir = Path(data_dir)
    checkpoint_dir = Path(checkpoint_dir)
    history_dir = Path(history_dir)
    output_dir = Path(output_dir)
    error_dir = Path(error_dir)

    print("Generating training-history plots...")
    save_history_plots(history_dir, output_dir / "training_curves")

    print("Evaluating saved checkpoints and generating comparison plots...")
    class_names, test_loader, y_true, predictions, results = evaluate_all(
        data_dir, checkpoint_dir, output_dir, batch_size, num_workers
    )

    print("Generating fine-tuned ResNet18 error analysis...")
    save_best_model_error_analysis(
        data_dir, class_names, y_true, predictions, error_dir,
        max_images=max_misclassified,
    )

    print("\nCompleted. Outputs:")
    print("Visualizations:", output_dir.resolve())
    print("Error analysis:", error_dir.resolve())
    print("Model comparison:\n", results[["model", "test_accuracy", "macro_f1"]].to_string(index=False))
    return results


def main():
    parser = argparse.ArgumentParser(description="Visualize six model results and analyze fine-tuned ResNet18 errors.")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--checkpoint_dir", default="artifacts/checkpoints")
    parser.add_argument("--history_dir", default="artifacts/checkpoints")
    parser.add_argument("--output_dir", default="artifacts/visualizations")
    parser.add_argument("--error_dir", default="artifacts/error_analysis")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_misclassified", type=int, default=24)
    args = parser.parse_args()

    generate_visualizations_and_error_analysis(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        history_dir=args.history_dir,
        output_dir=args.output_dir,
        error_dir=args.error_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_misclassified=args.max_misclassified,
    )


if __name__ == "__main__":
    main()
