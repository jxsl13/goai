"""Alternate Go tape benchmarks and eager CPU autograd on the same fixtures."""

import csv
import os
import subprocess
import sys
import timeit

import torch


def compare(benchmark, fixture, steps=6, case_count=6, torch_modes=("torch64", "native"), cast32=False):
    binary, *pilot = sys.argv[1:]
    arms = [("cast", binary), ("direct", binary)]
    if cast32:
        arms.insert(1, ("cast32", binary))
    arms.extend((label, None) for label in torch_modes)
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    run_trials(benchmark, fixture, steps, case_count, arms)


def run_trials(benchmark, fixture, steps, case_count, arms):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, path in arms[::1 if trial % 2 else -1]:
                if path is None:
                    for case in cases:
                        fn = fixture(case, label)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                method = {"cast": "Cast", "cast32": "Cast32"}.get(label, "Direct")
                lines = subprocess.check_output(
                    [path, "-test.run=^$", f"-test.bench=^{benchmark}$/^{method}-",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removeprefix(method + "-").removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == case_count and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()
