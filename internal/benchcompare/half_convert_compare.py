"""Interleave CPU binary16 conversions and FP16 optimizer steps."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import fixture as optimizer


def conversion(case):
    op, kind, size = case.split("-")
    i = torch.arange(int(size))
    words = (0x3400 + i % 1024) | ((i % 2) << 15)
    if kind == "tiny":
        words &= 0x83ff
    if kind == "sparse":
        words[i % 4 != 0] = 0
    if kind == "special":
        words[::257] = 0x7c01
    src = words.short().view(torch.float16)
    if op == "narrow":
        src = src.float()
    dst = torch.empty_like(src, dtype=torch.float32 if op == "widen" else torch.float16)
    return lambda: dst.copy_(src)


def main():
    before, after, opt_before, opt_after = sys.argv[1:]
    arms = [("before", before, opt_before), ("after", after, opt_after),
            ("torch", None, None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, half, nn in arms[::1 if trial % 2 else -1]:
                if half is None:
                    for case in cases:
                        if case.startswith(("widen-", "narrow-")):
                            fn = conversion(case)
                            count = max(32, 16000000 // int(case.split("-")[-1]))
                        else:
                            fn = optimizer(case)
                            count = 12
                        fn()
                        ns = timeit.timeit(fn, number=count) * 1e9 / count
                        out.writerow((threads, trial, label, case, round(ns, 2), "", ""))
                    continue
                seen = []
                jobs = [(nn, "nn", "^BenchmarkMixedOptimizerStep$/.*-f16-", "12x")]
                if threads == 1:
                    jobs.append((half, "internal/half", "^BenchmarkHalfConvert$", "50ms"))
                for exe, cwd, bench, duration in jobs:
                    lines = subprocess.check_output(
                        [exe, "-test.run=^$", f"-test.bench={bench}",
                         f"-test.benchtime={duration}", "-test.benchmem"], cwd=cwd,
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            name, _, ns, _, size, _, allocs, *_ = line.split()
                            case = name.split("/")[1].removesuffix(f"-{threads}")
                            seen.append(case)
                            out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == (32 if threads == 1 else 8) and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
