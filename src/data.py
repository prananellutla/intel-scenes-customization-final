"""Intel Image Classification data pipeline (Week 8 dataset-specific adaptation)."""
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloaders(data_dir="data", batch_size=BATCH_SIZE, num_workers=2, seed=SEED):
    """
    Expected:
      data/seg_train/<class_name>/*.jpg
      data/seg_test/<class_name>/*.jpg
    seg_pred is intentionally ignored because it is unlabeled.
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "seg_train"
    test_dir = data_dir / "seg_test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Expected {train_dir} and {test_dir}. Extract Intel dataset into data/seg_train and data/seg_test."
        )

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    augmented_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Two train dataset views share the same ordered samples, allowing augmentation
    # to be switched on/off without changing the train/validation indices.
    base_train = datasets.ImageFolder(train_dir, transform=train_transform)
    aug_train = datasets.ImageFolder(train_dir, transform=augmented_transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transform)

    if base_train.classes != test_dataset.classes:
        raise ValueError(f"Train/test class mismatch: {base_train.classes} vs {test_dataset.classes}")
    if len(base_train.classes) != 6:
        raise ValueError(f"Expected six Intel scene classes, found {len(base_train.classes)}: {base_train.classes}")

    indices = np.arange(len(base_train))
    labels = np.array(base_train.targets)
    train_idx, val_idx = train_test_split(
        indices, test_size=0.10, random_state=seed, stratify=labels
    )
    train_dataset = Subset(base_train, train_idx)
    augmented_train_dataset = Subset(aug_train, train_idx)
    val_dataset = Subset(base_train, val_idx)

    common = dict(batch_size=batch_size, num_workers=num_workers,
                  pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    augmented_train_loader = DataLoader(augmented_train_dataset, shuffle=True, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    print("Classes:", base_train.classes)
    print(f"Train: {len(train_dataset)} | Validation: {len(val_dataset)} | Test: {len(test_dataset)}")
    print("Train class counts:", {c: int(np.sum(labels[train_idx] == i)) for i, c in enumerate(base_train.classes)})
    print("Validation class counts:", {c: int(np.sum(labels[val_idx] == i)) for i, c in enumerate(base_train.classes)})
    print("Test class counts:", {c: int(test_dataset.targets.count(i)) for i, c in enumerate(test_dataset.classes)})

    return train_loader, augmented_train_loader, val_loader, test_loader, base_train.classes
