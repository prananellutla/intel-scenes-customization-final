"""Training and validation loop for Week 8 six-class image classification."""
import copy
import csv
import time
from pathlib import Path

import torch

from .components import TopKAccuracy, MacroF1Meter


def run_experiment(
    model_fn,
    loss_fn,
    experiment_name,
    train_loader,
    val_loader,
    device=None,
    epochs=8,
    lr=1e-3,
    save_dir="artifacts/checkpoints",
    optimizer_name="adam",
):
    """Train one model and select the checkpoint with the best validation Macro-F1.

    Args:
        model_fn: Zero-argument callable that returns a fresh model.
        loss_fn: Loss module/callable accepting (logits, labels).
        experiment_name: Used in checkpoint and CSV filenames.
        train_loader: Yields (images, labels) for training.
        val_loader: Yields (images, labels) for validation.
        device: Optional torch.device or device string.
        epochs: Number of training epochs.
        lr: Learning rate.
        save_dir: Output directory for checkpoints and history.
        optimizer_name: Currently 'adam' or 'adamw'.

    Returns:
        model, history, best_val_macro_f1, throughput, elapsed_seconds
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if lr <= 0:
        raise ValueError("lr must be positive")

    device = torch.device(
        device if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = model_fn().to(device)

    # Important for frozen transfer learning: optimize trainable parameters only.
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise ValueError("Model has no trainable parameters.")

    optimizer_name = optimizer_name.lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable_parameters, lr=lr)
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(trainable_parameters, lr=lr)
    else:
        raise ValueError("optimizer_name must be 'adam' or 'adamw'")

    history = []
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    start = time.time()
    samples_seen = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        train_samples = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            train_samples += batch_size
            samples_seen += batch_size

        if train_samples == 0:
            raise ValueError("train_loader produced no samples.")
        train_loss = running_loss / train_samples

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        top1 = TopKAccuracy(k=1)
        macro_f1 = MacroF1Meter(C=6)

        with torch.inference_mode():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, dtype=torch.long, non_blocking=True)

                logits = model(images)
                loss = loss_fn(logits, labels)

                batch_size = images.size(0)
                val_loss_sum += loss.item() * batch_size
                val_samples += batch_size
                top1.update(logits, labels)
                macro_f1.update(logits, labels)

        if val_samples == 0:
            raise ValueError("val_loader produced no samples.")

        val_loss = val_loss_sum / val_samples
        val_accuracy = top1.compute()
        val_macro_f1 = macro_f1.compute()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_top1_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        }
        history.append(row)

        print(
            f"{experiment_name} | Epoch {epoch}/{epochs} "
            f"Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} "
            f"| Val Top-1 Acc {val_accuracy:.4f} "
            f"| Val Macro-F1 {val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start
    model.load_state_dict(best_state)
    throughput = samples_seen / max(elapsed, 1e-9)

    output_dir = Path(save_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / f"{experiment_name}.pth"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "experiment": experiment_name,
            "best_val_macro_f1": best_f1,
            "epochs": epochs,
            "learning_rate": lr,
        },
        checkpoint_path,
    )

    history_path = output_dir / f"{experiment_name}_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    print(
        f"{experiment_name} | elapsed {elapsed:.1f}s "
        f"| throughput {throughput:.1f} samples/s "
        f"| checkpoint: {checkpoint_path}"
    )
    return model, history, best_f1, throughput, elapsed
