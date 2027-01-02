"""Warm split-half RoPE training with cached angles and position offset 17."""

import math

import torch

from half_tape_trials import compare
from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape = case.split("-")
    rows, heads, width = map(int, shape.split("x"))
    dt = DTYPES[dtype]
    work = torch.float64 if mode == "torch64" else dt
    index = torch.arange(rows * heads * width).view(rows, heads, width)
    x = (((index * 73) % 251 - 125).float() / 128).to(dt).requires_grad_()
    up = (((index * 73 + 11) % 251 - 125).float() / 128).to(dt)
    freq = torch.tensor([math.pow(10000, -2 * i / width) for i in range(width // 2)],
                        dtype=torch.float64)
    angle = torch.arange(17, 17 + rows).view(rows, 1, 1) * freq
    c, s = angle.cos().to(work), angle.sin().to(work)

    def run():
        a, u = x.to(work), up.to(work)
        lo, hi = a.chunk(2, dim=-1)
        y = torch.cat((torch.addcmul(lo * c, hi, s, value=-1),
                       torch.addcmul(hi * c, lo, s)), dim=-1)
        dx, = torch.autograd.grad(y, a, u)
        return y.to(dt), dx.to(dt)

    return run


if __name__ == "__main__":
    compare("BenchmarkHalfRoPE", fixture, steps=12)
