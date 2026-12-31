"""Compare pairwise policy losses and both gradients on CPU."""

import torch
import torch.nn.functional as F

from division_training_compare import compare


def training(case, mode):
    kind, length, dt = case.split("-")
    n = int(length)
    indices = torch.arange(n) * 71
    dtype = torch.float32 if dt == "f32" else torch.float64
    analytic = mode == "analytic"

    def vector(period, shift):
        return (indices % period + shift).to(dtype) / 128

    w = vector(251, -384).requires_grad_(not analytic)
    l = vector(227, -397).requires_grad_(not analytic)
    rw, rl = vector(239, -413), vector(197, -400)
    ref = rw - rl

    def step():
        if kind in ("dpo", "ipo"):
            gap = (w - rw) - (l - rl) if mode == "torch" else (w - l) - ref
            if kind == "ipo":
                d = gap - 5
                loss = d.square().mean()
                if analytic:
                    dw = d * (2 / n)
                    return loss, (dw, -dw)
                return loss, torch.autograd.grad(loss, (w, l))
            z = 0.1 * gap
        elif kind == "orpo":
            pw, pl = w.exp(), l.exp()
            z = (w - l) - ((-pw).log1p() - (-pl).log1p())
        elif kind == "simpo":
            z = 2 * (w - l) - 1
        else:
            z = 0.1 * (w - l)

        cost = -F.logsigmoid(z) if mode == "logsigmoid" else F.softplus(-z)
        if kind == "orpo":
            cost = 0.1 * cost - w
        elif kind == "cpo":
            cost = cost - w
        loss = cost.mean()
        if not analytic:
            return loss, torch.autograd.grad(loss, (w, l))
        s = (-z).sigmoid()
        if kind == "orpo":
            return loss, ((-1 - 0.1 * s / (1 - pw)) / n, 0.1 * s / (1 - pl) / n)
        dl = s * ((2 if kind == "simpo" else 0.1) / n)
        dw = -dl - 1 / n if kind == "cpo" else -dl
        return loss, (dw, dl)

    return step


if __name__ == "__main__":
    compare("^BenchmarkPairTraining$", 40, ("torch", "logsigmoid", "analytic"), training)
