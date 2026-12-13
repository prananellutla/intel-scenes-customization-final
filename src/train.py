"""Week 7 experiment-loop pattern adapted to Intel scene classification."""
import copy
import csv
import time
from pathlib import Path
import torch
from .components import MulticlassAccuracy, MulticlassF1Meter


def run_experiment(model_fn, loss_fn, experiment_name, train_loader, val_loader,
                   device=None, epochs=8, lr=1e-3, save_dir="artifacts/checkpoints"):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_fn().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    start = time.time()
    samples_seen = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            samples_seen += images.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        acc, f1 = MulticlassAccuracy(), MulticlassF1Meter(num_classes=6)
        with torch.inference_mode():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                val_loss += loss_fn(logits, labels).item() * images.size(0)
                acc.update(logits, labels)
                f1.update(logits, labels)
        val_loss /= len(val_loader.dataset)
        val_acc, val_f1 = acc.compute(), f1.compute()
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
               "val_accuracy": val_acc, "val_macro_f1": val_f1}
        history.append(row)
        print(f"{experiment_name} | Epoch {epoch}/{epochs} "
              f"Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f} "
              f"| Val Acc {val_acc:.4f} | Val Macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start
    model.load_state_dict(best_state)
    throughput = samples_seen / max(elapsed, 1e-9)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(),
                "experiment": experiment_name,
                "best_val_macro_f1": best_f1}, Path(save_dir) / f"{experiment_name}.pth")
    with open(Path(save_dir) / f"{experiment_name}_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"{experiment_name} | elapsed {elapsed:.1f}s | throughput {throughput:.1f} samples/s")
    return model, history, best_f1, throughput, elapsed
