"""Final test-set evaluation and visual diagnostics."""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from .components import MulticlassAccuracy, MulticlassF1Meter, TopKAccuracy
from .models import count_parameters


def evaluate_model(model, test_loader, class_names, device=None, output_dir="artifacts/plots"):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()
    accuracy, macro_f1, top5 = MulticlassAccuracy(), MulticlassF1Meter(6), TopKAccuracy(k=5)
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in test_loader:
            logits = model(images.to(device))
            labels_device = labels.to(device)
            accuracy.update(logits, labels_device)
            macro_f1.update(logits, labels_device)
            top5.update(logits, labels_device)
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(logits.argmax(1).cpu().numpy().tolist())

    print("Test accuracy:", round(accuracy.compute(), 4))
    print("Test macro-F1:", round(macro_f1.compute(), 4))
    print("Test top-5 accuracy:", round(top5.compute(), 4))
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(9, 8))
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    return {"accuracy": accuracy.compute(), "macro_f1": macro_f1.compute(),
            "top5_accuracy": top5.compute(), "parameters": count_parameters(model),
            "confusion_matrix": cm}


def plot_training_history(history, name="model", output_dir="artifacts/plots"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [x["epoch"] for x in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [x["train_loss"] for x in history], label="Train")
    axes[0].plot(epochs, [x["val_loss"] for x in history], label="Validation")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(True)
    axes[1].plot(epochs, [x["val_accuracy"] for x in history], label="Accuracy")
    axes[1].plot(epochs, [x["val_macro_f1"] for x in history], label="Macro-F1")
    axes[1].set_title("Validation metrics"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / f"{name}_curves.png", dpi=160)
    plt.close(fig)
