"""Custom PyTorch components reused from Week 7 and configured for six classes."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function, gradcheck


def swish(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    return x * torch.sigmoid(beta * x)


class Swish(nn.Module):
    # Week 7 implementation retained: fixed or learnable beta.
    def __init__(self, beta: float = 1.0, learnable: bool = False):
        super().__init__()
        if learnable:
            self.log_beta = nn.Parameter(torch.log(torch.tensor(float(beta))))
            self._fixed_beta = None
        else:
            self.register_parameter("log_beta", None)
            self._fixed_beta = float(beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        beta = self._fixed_beta if self.log_beta is None else self.log_beta.exp()
        return x * torch.sigmoid(beta * x)


class HardSwishFn(Function):
    # Week 7 custom autograd implementation retained.
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return x * torch.clamp((x + 3.0) / 6.0, 0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad = torch.zeros_like(x)
        mask_mid = (x > -3.0) & (x < 3.0)
        grad[mask_mid] = x[mask_mid] / 3.0 + 0.5
        grad[x >= 3.0] = 1.0
        return grad_out * grad


class HardSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return HardSwishFn.apply(x)


class ResidualConv(nn.Module):
    # Week 7 residual branch; channel-preserving and compatible with feature maps.
    def __init__(self, channels, activation=None, p_drop: float = 0.1,
                 alpha_init: float = 1e-3):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.act = activation if activation is not None else nn.ReLU()
        self.bn = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(p_drop)
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(float(alpha_init))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.bn(h)
        h = self.act(h)
        h = self.drop(h)
        return x + self.log_alpha.exp() * h


class SqueezeExcite2d(nn.Module):
    # Week 7 channel-attention implementation retained.
    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        hidden = max(channels // r, 1)
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        s = x.mean(dim=(2, 3))
        g = self.fc2(F.relu(self.fc1(s)))
        g = torch.sigmoid(g).view(b, c, 1, 1)
        return x * g


class LabelSmoothingCE(nn.Module):
    # Week 7 log-softmax implementation retained.
    def __init__(self, epsilon=0.1):
        super().__init__()
        if not 0.0 <= epsilon <= 0.2:
            raise ValueError("epsilon must be between 0 and 0.2")
        self.epsilon = float(epsilon)

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        nll_loss = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=1)
        return ((1.0 - self.epsilon) * nll_loss +
                self.epsilon * smooth_loss).mean()


class FocalLossMulticlass(nn.Module):
    # Week 7 multiclass focal loss retained.
    def __init__(self, alpha=1.0, gamma=2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        return (-self.alpha * (1.0 - pt).pow(self.gamma) * log_pt).mean()


class MulticlassAccuracy:
    """Week 7 streaming top-1 accuracy."""
    def __init__(self):
        self.correct, self.total = 0, 0

    @torch.no_grad()
    def update(self, logits, y_true):
        pred = logits.argmax(dim=1).view(-1)
        y = y_true.view(-1).long()
        self.correct += int((pred == y).sum())
        self.total += int(y.numel())

    def compute(self):
        return self.correct / max(self.total, 1)

    def reset(self):
        self.correct, self.total = 0, 0


class MulticlassF1Meter:
    """Week 7 streaming macro-F1; set num_classes=6 for Intel."""
    def __init__(self, num_classes: int = 6):
        self.C = int(num_classes)
        self.tp = torch.zeros(self.C, dtype=torch.long)
        self.fp = torch.zeros(self.C, dtype=torch.long)
        self.fn = torch.zeros(self.C, dtype=torch.long)

    @torch.no_grad()
    def update(self, logits, y_true):
        pred = logits.argmax(dim=1).view(-1).cpu()
        y = y_true.view(-1).long().cpu()
        for c in range(self.C):
            self.tp[c] += ((pred == c) & (y == c)).sum()
            self.fp[c] += ((pred == c) & (y != c)).sum()
            self.fn[c] += ((pred != c) & (y == c)).sum()

    def compute(self):
        tp, fp, fn = self.tp.float(), self.fp.float(), self.fn.float()
        precision = tp / torch.clamp_min(tp + fp, 1)
        recall = tp / torch.clamp_min(tp + fn, 1)
        f1 = 2 * precision * recall / torch.clamp_min(precision + recall, 1e-12)
        return float(f1.mean())

    def reset(self):
        self.tp.zero_()
        self.fp.zero_()
        self.fn.zero_()


class TopKAccuracy:
    """Week 7 streaming top-k accuracy. Use k=1 or k=5 for six classes."""
    def __init__(self, k=5):
        self.k, self.correct, self.total = k, 0, 0

    @torch.no_grad()
    def update(self, logits, targets):
        predictions = logits.topk(self.k, dim=1).indices
        self.correct += int((predictions == targets.unsqueeze(1)).any(dim=1).sum())
        self.total += targets.numel()

    def compute(self):
        return self.correct / max(self.total, 1)

    def reset(self):
        self.correct, self.total = 0, 0


def run_gradchecks():
    torch.manual_seed(42)
    x = torch.randn(4, 4, dtype=torch.double, requires_grad=True) * 0.5
    ok_swish = gradcheck(lambda z: swish(z, beta=1.3), (x,), eps=1e-6, atol=1e-4)
    x2 = torch.empty(4, 4, dtype=torch.double).uniform_(-2.5, 2.5)
    x2.requires_grad_(True)
    ok_hardswish = gradcheck(HardSwishFn.apply, (x2,), eps=1e-6, atol=1e-4)
    return ok_swish, ok_hardswish
