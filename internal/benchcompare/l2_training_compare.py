"""Match the Go L2 and gated DeltaNet training fixtures on CPU."""

import torch

from delta_training_compare import training as delta
from division_training_compare import compare


def training(case, mode):
    if case.endswith("-true"):
        return delta(case, mode)
    shape, kind = case.split("-")
    rows, width = map(int, shape.split("x"))
    dtype = torch.float32 if kind == "f32" else torch.float64
    indices = torch.arange(rows * width).reshape(rows, width) * 71
    x = ((indices % 251 - 125).to(dtype) / 256).requires_grad_()
    seed = (indices % 227 - 113).to(dtype) / 256

    def step():
        ss = x.square().sum(-1, keepdim=True) + 1e-6
        y = x / ss.sqrt() if mode == "torch" else x * ss.rsqrt()
        return y, torch.autograd.grad(y, (x,), seed)

    return step


if __name__ == "__main__":
    compare("^Benchmark(L2|Delta)Training$/^([0-9]+x[0-9]+-f(32|64)|[0-9]+x[0-9]+x[0-9]+-f32-true)$",
            13, ("torch", "rsqrt"), training)
