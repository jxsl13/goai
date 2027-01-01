"""Interleave GoAI SAM with PyTorch's eager tensor operations."""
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
    if layout:
        g = g.t()
    # Time the same fixed-gradient work, excluding both model passes.
    # Keep one FP64 control and one with parameter-precision state.
    dtype = p.dtype if native else torch.float64
    w = p if p.dtype == dtype else torch.empty_like(p, dtype=dtype)
    # Fused CPU AdamW needs a gradient with the parameter layout.
    direct = g.dtype == dtype and (kind == "sam" or g.is_contiguous())
    grad = g if direct else torch.empty_like(w)
    perturbation = torch.empty_like(w)
    if kind == "samadamw":
        w.grad = grad
        opt = torch.optim.AdamW([w], lr=1 / 1024, weight_decay=0.01, fused=True)

    def step():
        if grad is not g:
            grad.copy_(g)
        scale = 0.05 / (torch.linalg.vector_norm(grad).item() + 1e-12)
        torch.mul(grad, scale, out=perturbation)
        if w is not p:
            w.copy_(p)
        w.add_(perturbation)
        if w is not p:
            p.copy_(w)
            w.copy_(p)
        w.sub_(perturbation)
        if w is not p:
            p.copy_(w)
        if kind == "samadamw":
            if w is not p:
                w.copy_(p)
            opt.step()
            if w is not p:
                p.copy_(w)
        return p

    return step


def main():
    before, tiled, after = sys.argv[1:]
    arms = [("before", before), ("tiled", tiled), ("after", after), ("torch", None), ("native", None)]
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
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkSAMPrecision$",
                     f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert seen and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
