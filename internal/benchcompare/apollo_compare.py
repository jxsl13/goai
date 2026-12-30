"""Eager PyTorch APOLLO equations with BenchmarkAPOLLOProjectedStep bases."""

import argparse
import math
from pathlib import Path
import statistics
import timeit

import torch
from safetensors.torch import load_file


def make_step(path):
    dims, rank = path.stem.split("-r")
    rows, cols = map(int, dims.split("x"))
    rank = int(rank)
    basis = load_file(path)["basis"]
    assert basis.dtype == torch.float64 and basis.shape == (rank, min(rows, cols))
    idx = torch.arange(rows * cols).view(rows, cols)
    weight = (idx % 251 - 125).float() / 256
    gradient = (idx % 239 - 119).float() / 1024
    left = rows <= cols
    mini = rank == 1
    axis = None if mini else (0 if left else 1)
    rate = 0.001 * (math.sqrt(128) if mini else 1)
    m = torch.zeros((rank, cols) if left else (rows, rank), dtype=torch.float64)
    v = torch.zeros_like(m)
    t = 0
    prev = 0.0

    def step():
        nonlocal t, prev
        t += 1
        g = gradient.double()
        raw = basis @ g if left else g @ basis.T
        m.mul_(0.9).add_(raw, alpha=1 - 0.9)
        v.mul_(0.999).addcmul_(raw, raw, value=1 - 0.999)
        denom = torch.div(v, 1 - 0.999**t).sqrt_().add_(1e-8)
        updated = torch.div(m, 1 - 0.9**t).div_(denom)
        raw_norm = torch.linalg.vector_norm(raw, dim=axis, keepdim=True)
        scale = torch.linalg.vector_norm(updated, dim=axis, keepdim=True)
        scale.div_(raw_norm).masked_fill_(raw_norm == 0, 0)
        g.mul_(scale)
        norm = torch.linalg.vector_norm(g).item()
        if prev > 0 and norm > 1.01 * prev:
            g.mul_(1.01 * prev / norm)
            norm = 1.01 * prev
        prev = norm
        weight.add_(g, alpha=-rate)

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for path in sorted(args.directory.glob("*x*-r*.safetensors")):
        samples = []
        for _ in range(7):
            step = make_step(path)
            step()
            samples.append(timeit.timeit(step, number=8) * 1e9 / 8)
        print(path.stem, statistics.median(samples), "ns/step")


if __name__ == "__main__":
    main()
