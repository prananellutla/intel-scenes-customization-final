import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import gradcheck


class Swish(nn.Module):
    def __init__(self, learnable_beta=False):
        super().__init__()
        if learnable_beta:
            self.log_beta = nn.Parameter(torch.zeros(()))
            self.register_buffer("fixed_beta", None)
        else:
            self.register_parameter("log_beta", None)
            self.register_buffer("fixed_beta", torch.ones(()))

    def forward(self, x):
        beta = self.log_beta.exp() if self.log_beta is not None else self.fixed_beta
        return x * torch.sigmoid(beta * x)


class HardSwishFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * F.relu6(x + 3.0) / 6.0

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        gate = F.relu6(x + 3.0) / 6.0
        slope = torch.where(
            (x > -3.0) & (x < 3.0),
            torch.full_like(x, 1.0 / 6.0),
            torch.zeros_like(x),
        )
        return grad_output * (gate + x * slope)


class HardSwish(nn.Module):
    def forward(self, x):
        return HardSwishFn.apply(x)


class ResidualConv(nn.Module):
    def __init__(self, in_ch=None, activation=None, p_drop=0.1, alpha_init=0.001, *, channels=None):
        super().__init__()
        if in_ch is None:
            in_ch = channels
        elif channels is not None and channels != in_ch:
            raise ValueError("in_ch and channels must match when both are provided")
        if in_ch is None or in_ch <= 0:
            raise ValueError("in_ch must be a positive integer")
        if not 0.0 <= p_drop < 1.0:
            raise ValueError("p_drop must be in [0, 1)")
        if alpha_init <= 0.0:
            raise ValueError("alpha_init must be positive")
        if activation is None or activation == "swish":
            act = Swish()
        elif activation == "relu":
            act = nn.ReLU(inplace=False)
        elif activation == "hardswish":
            act = HardSwish()
        elif isinstance(activation, nn.Module):
            act = activation
        else:
            raise ValueError("activation must be None, 'swish', 'relu', 'hardswish', or an nn.Module")
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            act,
            nn.Dropout(p_drop),
        )
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha_init), dtype=torch.float32))

    def forward(self, x):
        return x + self.log_alpha.exp() * self.block(x)


class SqueezeExcite2d(nn.Module):
    def __init__(self, channels, r=16):
        super().__init__()
        if channels <= 0 or r <= 0:
            raise ValueError("channels and r must be positive")
        hidden = max(1, channels // r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(self.pool(x))


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1, *, epsilon=None):
        super().__init__()
        if epsilon is not None:
            eps = epsilon
        if not 0.0 <= eps <= 0.2:
            raise ValueError("eps must be in [0, 0.2]")
        self.eps = float(eps)

    def forward(self, logits, target):
        log_probs = F.log_softmax(logits, dim=1)
        target = target.long().view(-1)
        nll = -log_probs.gather(dim=1, index=target.unsqueeze(1)).squeeze(1)
        smooth = -log_probs.mean(dim=1)
        return ((1.0 - self.eps) * nll + self.eps * smooth).mean()


class FocalLossMulticlass(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = float(gamma)
        if alpha is None:
            self.register_buffer("alpha", None)
        else:
            alpha_tensor = torch.as_tensor(alpha, dtype=torch.float32)
            if torch.any((alpha_tensor < 0) | (alpha_tensor > 1)):
                raise ValueError("alpha values must be in [0, 1]")
            self.register_buffer("alpha", alpha_tensor)

    def forward(self, logits, target):
        target = target.long().view(-1)
        num_classes = logits.shape[1]
        target_one_hot = F.one_hot(target, num_classes=num_classes).to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, target_one_hot, reduction="none")
        probabilities = torch.sigmoid(logits)
        p_t = probabilities * target_one_hot + (1.0 - probabilities) * (1.0 - target_one_hot)
        loss = ((1.0 - p_t).clamp_min(0.0) ** self.gamma) * bce
        if self.alpha is not None:
            alpha = self.alpha.to(device=logits.device, dtype=logits.dtype)
            if alpha.ndim == 0:
                alpha_t = alpha * target_one_hot + (1.0 - alpha) * (1.0 - target_one_hot)
            elif alpha.numel() == num_classes:
                alpha = alpha.reshape(1, num_classes)
                alpha_t = alpha * target_one_hot + (1.0 - alpha) * (1.0 - target_one_hot)
            else:
                raise ValueError("alpha must be a scalar or have one value per class")
            loss = loss * alpha_t
        return loss.sum(dim=1).mean()


class MacroF1Meter:
    def __init__(self, C=6, *, num_classes=None):
        if num_classes is not None:
            C = num_classes
        if C <= 0:
            raise ValueError("C must be positive")
        self.C = int(C)
        self.cm = torch.zeros(self.C, self.C, dtype=torch.long)

    @torch.no_grad()
    def update(self, logits, target):
        pred = logits.argmax(dim=1).reshape(-1).cpu()
        target = target.reshape(-1).long().cpu()
        if pred.numel() != target.numel():
            raise ValueError("logits and target batch sizes do not match")
        if torch.any((target < 0) | (target >= self.C)):
            raise ValueError("target contains a class index outside [0, C-1]")
        indices = target * self.C + pred
        self.cm += torch.bincount(indices, minlength=self.C * self.C).reshape(self.C, self.C)

    def compute(self):
        cm = self.cm.float()
        true_positive = cm.diag()
        f1 = 2.0 * true_positive / (cm.sum(dim=0) + cm.sum(dim=1)).clamp_min(1.0)
        return float(f1.mean().item())

    def reset(self):
        self.cm.zero_()


class MulticlassF1Meter(MacroF1Meter):
    def __init__(self, num_classes=6):
        super().__init__(C=num_classes)


class TopKAccuracy:
    def __init__(self, k=1):
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = int(k)
        self.correct = 0
        self.total = 0

    @torch.no_grad()
    def update(self, logits, target):
        if self.k > logits.shape[1]:
            raise ValueError("k cannot exceed the number of classes")
        target = target.reshape(-1)
        predictions = logits.topk(self.k, dim=1).indices
        self.correct += int(predictions.eq(target.unsqueeze(1)).any(dim=1).sum().item())
        self.total += int(target.numel())

    def compute(self):
        return self.correct / max(self.total, 1)

    def reset(self):
        self.correct = 0
        self.total = 0


def run_gradchecks():
    torch.manual_seed(42)
    x = torch.randn(4, 4, dtype=torch.double, requires_grad=True) * 0.5
    fixed_swish = Swish(learnable_beta=False).double()
    learnable_swish = Swish(learnable_beta=True).double()
    ok_swish = gradcheck(fixed_swish, (x,), eps=1e-6, atol=1e-4)
    ok_learnable_swish = gradcheck(learnable_swish, (x,), eps=1e-6, atol=1e-4)
    x2 = torch.empty(4, 4, dtype=torch.double).uniform_(-2.5, 2.5).requires_grad_(True)
    ok_hardswish = gradcheck(HardSwishFn.apply, (x2,), eps=1e-6, atol=1e-4)
    return ok_swish and ok_learnable_swish, ok_hardswish
