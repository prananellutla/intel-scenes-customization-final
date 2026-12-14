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

# Support execution either from the repository root or from inside src/.
try:
    from src.data import build_dataloaders
    from src.models import build_model, count_parameters
except ModuleNotFoundError:
    from data import build_dataloaders
    from models import build_model, count_parameters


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

