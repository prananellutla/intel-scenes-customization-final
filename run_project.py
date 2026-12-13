"""Entry point: run a compact baseline and custom model, then evaluate the best custom run."""
import torch
import torch.nn as nn
from src.data import set_seed, build_dataloaders
from src.models import BaselineCNN, CustomCNN
from src.train import run_experiment
from src.evaluate import evaluate_model, plot_training_history

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    train_loader, aug_train_loader, val_loader, test_loader, classes = build_dataloaders()

    baseline = run_experiment(BaselineCNN, nn.CrossEntropyLoss(), "baseline_cnn",
                              train_loader, val_loader, device=device, epochs=8)
    custom = run_experiment(
        lambda: CustomCNN(activation="swish", use_residual=True, use_se=True),
        nn.CrossEntropyLoss(), "custom_cnn", aug_train_loader, val_loader,
        device=device, epochs=8
    )
    plot_training_history(baseline[1], "baseline")
    plot_training_history(custom[1], "custom")
    best = custom if custom[2] >= baseline[2] else baseline
    evaluate_model(best[0], test_loader, classes, device=device)

if __name__ == "__main__":
    main()
