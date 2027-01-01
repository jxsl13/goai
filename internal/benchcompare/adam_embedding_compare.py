"""Time default AdamW on sparse and dense embedding-table gradients."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape, count, *alternate = case.split("-")
    rows, cols = map(int, shape.split("x"))
    count = int(count)
    p = ((torch.arange(rows * cols).view(rows, cols) % 251 - 125).float() / 256).to(DTYPES[dtype])
    ids = torch.arange(count) * 127 % rows
    values = ((torch.arange(count * cols).view(count, cols) % 239 - 119).float() / 1024).to(p.dtype)
    g = torch.zeros_like(p).index_copy_(0, ids, values)
    other = torch.zeros_like(p).index_copy_(0, ids + 1, values) if alternate else g
    # Match the FP64 state and round back to parameter precision after each step.
    # Also time both parameter-precision variants directly on their native buffers.
    w = p if mode != "fp64" or p.dtype == torch.float64 else p.double()
    opt = torch.optim.AdamW([w], lr=0.001, weight_decay=0.1,
                            fused=mode != "foreach", foreach=mode == "foreach")
    if w is not p:
        w.grad = torch.empty_like(w)

    def update():
        nonlocal g, other
        if w is p:
            w.grad = g
        else:
            w.copy_(p)
            w.grad.copy_(g)
        opt.step()
        if w is not p:
            p.copy_(w)
        g, other = other, g
        return p

    return update


def main():
    before, after = sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    arms = [("before", before), ("after", after), ("fp64", None),
            ("native", None), ("foreach", None)]
    steps = 8
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case, label)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkAdamEmbedding$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 16 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
