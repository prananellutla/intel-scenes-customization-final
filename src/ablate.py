"""Three controlled ablations required by Week 8, using the Week 7 run_experiment."""
import torch
import torch.nn as nn
from .components import LabelSmoothingCE, FocalLossMulticlass
from .models import CustomCNN
from .train import run_experiment


def run_ablations(train_loader, val_loader, epochs=5, device=None):
    results = {}
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A. Activation: ReLU vs Swish vs custom-backward HardSwish.
    for activation in ("relu", "swish", "hswish"):
        results[f"activation_{activation}"] = run_experiment(
            lambda a=activation: CustomCNN(activation=a, use_residual=True, use_se=True),
            nn.CrossEntropyLoss(), f"activation_{activation}",
            train_loader, val_loader, device=device, epochs=epochs
        )

    # B. Loss: CrossEntropy vs label smoothing vs focal.
    losses = {
        "cross_entropy": nn.CrossEntropyLoss(),
        "label_smoothing": LabelSmoothingCE(epsilon=0.1),
        "focal": FocalLossMulticlass(gamma=2.0),
    }
    for name, loss_fn in losses.items():
        results[f"loss_{name}"] = run_experiment(
            lambda: CustomCNN(activation="swish", use_residual=True, use_se=True),
            loss_fn, f"loss_{name}", train_loader, val_loader,
            device=device, epochs=epochs
        )

    # C. Layer: without vs with ResidualConv + SE.
    for name, residual, se in (
        ("without_residual_se", False, False),
        ("with_residual_se", True, True),
    ):
        results[name] = run_experiment(
            lambda r=residual, s=se: CustomCNN(
                activation="swish", use_residual=r, use_se=s
            ),
            nn.CrossEntropyLoss(), name, train_loader, val_loader,
            device=device, epochs=epochs
        )
    return results
