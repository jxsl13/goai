"""Dense CPU comparison for BenchmarkFrozenPrefix, excluding optimizer updates."""

import statistics
import timeit

import torch

from adapter_compare import matrix


def prefix(name):
    table = matrix(32768, 512).requires_grad_(name == "All")
    proj = matrix(512, 512).requires_grad_(name != "Adapter")
    w = matrix(512, 512).requires_grad_(name == "All")
    a = matrix(512, 8).requires_grad_()
    b = matrix(8, 512).requires_grad_()
    ids = torch.arange(16) % 13
    inputs = [p for p in (table, proj, w, a, b) if p.requires_grad]

    def step():
        x = torch.nn.functional.embedding(ids, table)
        h = x @ proj
        y = torch.add(h @ w, (h @ a) @ b, alpha=2)
        return torch.autograd.grad(y, inputs, torch.ones_like(y))

    return step


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for name in ("Adapter", "AdapterAndProjection", "All"):
        step = prefix(name)
        for _ in range(10):
            step()
        n = 50 if name == "All" else 1000
        times = timeit.repeat(step, number=n, repeat=7)
        print(name, round(statistics.median(times) * 1e9 / n), "ns/op")


if __name__ == "__main__":
    main()
