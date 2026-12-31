"""Supply absolute paths for CPU, nn and SIMD nn binaries, each before then after."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from distill_compare import distill
from gkd_compare import fixture


def operation(case):
    name, shape = case.split("/")
    if name == "TrainingLog":
        kind, n = shape.split("-")
        dtype = torch.float32 if kind == "f32" else torch.float64
        i = torch.arange(int(n), dtype=torch.int32)
        x = (1 + (i * 71) % 32768).to(dtype) / 32768
        return lambda: x.log()
    rows, width = map(int, shape.split("x"))
    if name == "GKDTraining":
        return fixture(rows, width, torch.float32, True)
    return distill(rows, width, torch.float64 if name.endswith("64") else torch.float32)


def main():
    old, new, nn_old, nn_new, simd_old, simd_new = sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for threads, pkg, regex, count, binaries in (
        (1, "backend/cpu", "TrainingLog", 32, [old, new]),
        (8, "backend/cpu", "TrainingLog", 32, [old, new]),
        (8, "nn", "(GKDTraining|DistillTraining(64)?)", 4, [nn_old, nn_new, simd_old, simd_new]),
    ):
        torch.set_num_threads(threads)
        cases = []
        arms = list(zip(("before", "after", "simd-before", "simd-after"), binaries))
        arms.append(("torch", None))
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = operation(case)
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^Benchmark{regex}$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd=pkg, text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name[9:].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size))
                assert len(seen) == 6 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
