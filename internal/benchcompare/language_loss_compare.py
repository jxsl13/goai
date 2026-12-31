"""Pass CPU before/after and nn before/after test binaries by absolute path."""

import sys

import torch
import torch.nn.functional as F

from logit_gradient_compare import compare
from supervised_compare import projected


def operation(case):
    name, shape = case.split("/")[:2]
    if name == "ProjectedLoss":
        return projected(shape, True)
    kind, dims, *options = shape.split("-")
    rows, cols = map(int, dims.split("x"))
    dtype = {"f32": torch.float32, "f64": torch.float64}[kind]
    i = torch.arange(rows * cols, dtype=torch.int32)
    logits = ((i % 251 - 125).to(dtype) / 32).view(rows, cols)
    if name == "LanguageSoftmax":
        return lambda: logits.softmax(dim=-1)
    assert name == "LanguageLoss"
    logits.requires_grad_()
    labels = (torch.arange(rows) * 71 + 3) % cols
    eps = 0.1 if options == ["smoothtrue"] else 0.0

    def step():
        loss = F.cross_entropy(logits, labels, label_smoothing=eps)
        return loss, torch.autograd.grad(loss, logits)

    return step


if __name__ == "__main__":
    old, new, nn_old, nn_new = sys.argv[1:]
    compare([
        ("backend/cpu", old, new, "^BenchmarkLanguage(Loss|Softmax)$", 28),
        ("nn", nn_old, nn_new, "^BenchmarkProjectedLoss$/^n(2048-k8|512-k16)-.*/^select$", 4),
    ], operation)
