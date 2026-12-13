import torch
from src.components import (
    Swish, HardSwishFn, ResidualConv, SqueezeExcite2d,
    LabelSmoothingCrossEntropy, FocalLossMulticlass, run_gradchecks
)


def test_week7_gradient_checks():
    assert run_gradchecks() == (True, True)


def test_custom_layers_shapes():
    x = torch.randn(2, 32, 16, 16)
    assert ResidualConv(32)(x).shape == x.shape
    assert SqueezeExcite2d(32)(x).shape == x.shape


def test_losses_for_six_classes():
    logits = torch.randn(4, 6, requires_grad=True)
    targets = torch.tensor([0, 1, 4, 5])
    for loss_fn in (LabelSmoothingCrossEntropy(0.1), FocalLossMulticlass(gamma=2)):
        loss = loss_fn(logits, targets)
        assert torch.isfinite(loss)
        loss.backward(retain_graph=True)


def test_activation_shapes():
    x = torch.randn(3, 4)
    assert Swish()(x).shape == x.shape
    assert HardSwishFn.apply(x).shape == x.shape
