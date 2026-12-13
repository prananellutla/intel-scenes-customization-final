"""Week 8 image-classification models: baseline, augmented, custom and transfer learning.

Expected input:  [B, 3, H, W]
Expected output: [B, num_classes] logits

AugmentedCNN intentionally shares the BaselineCNN architecture. Augmentation is
applied by the training dataset/transforms, not inside the model.
"""
import torch.nn as nn

from .components import Swish, HardSwish, ResidualConv, SqueezeExcite2d


def make_activation(name="relu"):
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "swish":
        # components.Swish uses learnable_beta, not beta/learnable.
        return Swish()  # Use the default constructor supported by the project component.
    if name in ("hardswish", "hswish", "hard_swish"):
        return HardSwish()
    raise ValueError("activation must be 'relu', 'swish', or 'hardswish'")


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, activation="relu", pool=True):
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            make_activation(activation),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2))
        super().__init__(*layers)


class BaselineCNN(nn.Module):
    """Compact Conv-BN-ReLU CNN with global average pooling."""
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, "relu"),
            ConvBlock(32, 64, "relu"),
            ConvBlock(64, 128, "relu", pool=False),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class AugmentedCNN(BaselineCNN):
    """Same architecture as BaselineCNN; train it using the augmentation pipeline."""
    pass


class CustomCNN(nn.Module):
    """Custom CNN using Swish/HardSwish, ResidualConv and SqueezeExcite2d."""
    def __init__(
        self,
        activation="swish",
        use_residual=True,
        use_se=True,
        num_classes=6,
        dropout=0.2,
    ):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, activation),
            ConvBlock(32, 64, activation),
            ConvBlock(64, 128, activation, pool=False),
        )
        self.use_residual = use_residual
        self.use_se = use_se
        if use_residual:
            self.residual = ResidualConv(
                128, activation=make_activation(activation), p_drop=0.1
            )
        if use_se:
            self.se = SqueezeExcite2d(128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        if self.use_residual:
            x = self.residual(x)
        if self.use_se:
            x = self.se(x)
        x = self.pool(x)
        return self.classifier(x)


class TransferLearningModel(nn.Module):
    """Torchvision pretrained model with a 6-class head.

    backbone: 'resnet18', 'mobilenet_v3_small', or 'efficientnet_b0'
    freeze_backbone=True trains only the replacement classification head.
    freeze_backbone=False fine-tunes the full pretrained network.
    """
    SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")

    def __init__(
        self,
        backbone="resnet18",
        num_classes=6,
        freeze_backbone=True,
        pretrained=True,
    ):
        super().__init__()
        try:
            from torchvision import models
        except Exception as exc:
            raise RuntimeError(
                "Transfer learning requires a working torchvision installation."
            ) from exc

        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"backbone must be one of {self.SUPPORTED_BACKBONES}"
            )

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Linear(in_features, num_classes)

        elif backbone == "mobilenet_v3_small":
            weights = (
                models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            self.backbone = models.mobilenet_v3_small(weights=weights)
            in_features = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)

        else:  # efficientnet_b0
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            # Re-enable gradients for the newly initialized classification head.
            head = (
                self.backbone.fc
                if backbone == "resnet18"
                else self.backbone.classifier[-1]
            )
            for parameter in head.parameters():
                parameter.requires_grad = True

    def forward(self, x):
        return self.backbone(x)


def build_model(
    model_name,
    num_classes=6,
    activation="swish",
    backbone="resnet18",
    freeze_backbone=True,
    pretrained=True,
):
    """Create a model by name for CLI/training integration."""
    name = model_name.lower()
    if name == "baseline":
        return BaselineCNN(num_classes=num_classes)
    if name == "augmented":
        return AugmentedCNN(num_classes=num_classes)
    if name == "custom":
        return CustomCNN(activation=activation, num_classes=num_classes)
    if name in ("transfer", "transfer_learning"):
        return TransferLearningModel(
            backbone=backbone,
            num_classes=num_classes,
            freeze_backbone=freeze_backbone,
            pretrained=pretrained,
        )
    raise ValueError(
        "model_name must be baseline, augmented, custom, or transfer"
    )


def count_parameters(model, trainable_only=True):
    parameters = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)
