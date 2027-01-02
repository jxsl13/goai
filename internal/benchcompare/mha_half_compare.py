"""Causal multi-head and grouped-query attention with all three gradients."""

import sys

import torch

from half_tape_trials import compare
from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape = case.split("-")
    rows, heads, kv, width = map(int, shape.split("x"))
    dt = DTYPES[dtype]
    work = {"torch64": torch.float64, "torch32": torch.float32, "native": dt}[mode]

    def values(n, i):
        index = torch.arange(rows * n * width).view(1, rows, n, width)
        x = (((index * 73 + 11 * i) % 251 - 125).float() / 128).to(dt)
        return x.transpose(1, 2).requires_grad_(i != 3)

    inputs = [values(n, i) for i, n in enumerate((heads, kv, kv, heads))]

    def run():
        q, k, v, up = (x.to(work) for x in inputs)
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=heads != kv)
        grads = torch.autograd.grad(y, (q, k, v), up)
        return tuple(x.to(dt) for x in (y, *grads))

    return run


if __name__ == "__main__":
    modes = ("torch64", "torch32", "native")
    if "--control" in sys.argv:
        sys.argv.remove("--control")
        modes = ("torch64", "torch32")
    compare("BenchmarkHalfMHA", fixture, steps=4, case_count=10,
            torch_modes=modes, cast32=True)
