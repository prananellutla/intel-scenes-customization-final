"""CNNs based on the Week 7 Baseline_B and CustomCNN, adapted for RGB/6 classes."""
import torch.nn as nn
from .components import Swish, HardSwish, ResidualConv, SqueezeExcite2d


def make_activation(name):
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "swish":
        return Swish(beta=1.0, learnable=True)
    if name in ("hswish", "hard_swish"):
        return HardSwish()
    raise ValueError("activation must be relu, swish, or hswish")


class BaselineCNN(nn.Module):
    """Compact Conv-BN-ReLU baseline with adaptive pooling for 224x224 RGB images."""
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


class CustomCNN(nn.Module):
    """
    Week 7 CustomCNN concept retained (pluggable activation, ResidualConv and SE).
    Architectural adaptation: RGB input, six logits and adaptive pooling for 224px.
    """
    def __init__(self, activation="swish", use_residual=True, use_se=True, num_classes=6):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), make_activation(activation), nn.MaxPool2d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), make_activation(activation), nn.MaxPool2d(2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128), make_activation(activation)
        )
        self.use_residual = use_residual
        self.use_se = use_se
        if use_residual:
            self.residual = ResidualConv(128, activation=make_activation(activation))
        if use_se:
            self.se = SqueezeExcite2d(128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        if self.use_residual:
            x = self.residual(x)
        if self.use_se:
            x = self.se(x)
        return self.fc_layers(self.pool(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
