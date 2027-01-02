"""Interleave CPU RMSNorm forward and both gradients, including output casts."""

import torch

from half_tape_trials import compare
from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape = case.split("-")
    rows, width = map(int, shape.split("x"))
    dt = DTYPES[dtype]

    def values(shape, offset):
        index = torch.arange(shape.numel()).reshape(shape)
        return (((index * 73 + offset) % 251 - 125).float() / 128).to(dt)

    x = values(torch.Size((rows, width)), 0).requires_grad_()
    g = values(torch.Size((width,)), 31).requires_grad_()
    up = values(x.shape, 11)

    def run():
        a, gamma, u = x, g, up
        if mode == "torch64":
            a, gamma, u = x.double(), g.double(), up.double()
        y = torch.nn.functional.rms_norm(a, (width,), gamma, eps=1e-5)
        dx, dg = torch.autograd.grad(y, (a, gamma), u)
        return y.to(dt), dx.to(dt), dg.to(dt)

    return run


if __name__ == "__main__":
    compare("BenchmarkHalfRMSNorm", fixture)
