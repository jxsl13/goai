"""Interleave GoAI Muon with PyTorch's eager tensor operations."""
import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, native):
    _, pd, gd, shape, *layout = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    g = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
    if layout:
        g = g.t().contiguous().t()
    if native:
        opt = torch.optim.Muon([p], lr=0.02, weight_decay=0.01)
        p.grad = g if g.dtype == p.dtype else torch.empty_like(p)

        def native_step():
            if p.grad is not g:
                p.grad.copy_(g)
            opt.step()
            return p

        return native_step

    # GoAI uses FP64 throughout Newton-Schulz. Match its additive
    # normalization epsilon and round the weight after each update.
    w = p if p.dtype == torch.float64 else torch.empty_like(p, dtype=torch.float64)
    grad = g if g.dtype == torch.float64 else torch.empty_like(w)
    buf = torch.zeros_like(w)
    rate = 0.02 * max(1, rows / cols) ** 0.5

    def step():
        if grad is not g:
            grad.copy_(g)
        buf.lerp_(grad, 1 - 0.95)
        x = grad.lerp(buf, 0.95)
        if rows > cols:
            x = x.t()
        x.div_(x.norm().add_(1e-7))
        for _ in range(5):
            gram = x @ x.t()
            b = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
            x = torch.addmm(x, b, x, beta=3.4445)
        if w is not p:
            w.copy_(p)
        w.mul_(1 - 0.02 * 0.01).add_(x.t() if rows > cols else x, alpha=-rate)
        if w is not p:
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
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkMuon(Precision|Workspace)$",
                     f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        if name.startswith("BenchmarkMuonWorkspace"):
                            case = case.replace("muon-", "workspace-")
                        else:
                            seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert seen and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
