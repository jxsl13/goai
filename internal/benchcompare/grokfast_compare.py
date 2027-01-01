"""Interleave GoAI Grokfast with PyTorch's eager tensor operations."""
import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, native):
    kind, pd, gd, shape, *layout = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    g = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
    other = ((idx % 211 - 105).float() / 1024).to(DTYPES[gd])
    gradients = (g.t(), other.t()) if layout else (g, other)
    dtype = p.dtype if native else torch.float64
    w = p if p.dtype == dtype else torch.empty_like(p, dtype=dtype)
    state = torch.zeros_like(w)
    grad = torch.empty_like(w)
    amplified = torch.empty_like(w)
    rounded = torch.empty_like(p)
    ring = [torch.empty_like(w) for _ in range(4)] if kind == "ma" else None
    t = 0

    def step():
        nonlocal t
        src = gradients[t % 2]
        x = src if src.dtype == dtype else grad.copy_(src)
        if kind == "ema":
            if t == 0:
                state.copy_(x)
            state.mul_(0.98).add_(x, alpha=1 - 0.98)
            torch.add(x, state, alpha=2, out=amplified)
        else:
            slot = ring[t % 4]
            if t >= 4:
                state.sub_(slot)
            slot.copy_(x)
            state.add_(x)
            if t >= 3:
                torch.add(x, state, alpha=5 / 4, out=amplified)
            else:
                amplified.copy_(x)
        t += 1
        if w is p:
            w.add_(amplified, alpha=-1 / 1024)
        else:
            # GoAI passes a parameter-precision gradient into SGD.
            rounded.copy_(amplified)
            w.copy_(p).add_(rounded, alpha=-1 / 1024)
            p.copy_(w)
        return p

    return step


def main():
    before, after = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None), ("native", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    count = 6
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = fixture(case, label == "native")
                        for _ in range(4):
                            step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkGrokfast(Precision|MAWindow)$",
                     f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        if name.startswith("BenchmarkGrokfastMAWindow"):
                            case = "window-" + case
                        else:
                            seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert seen and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
