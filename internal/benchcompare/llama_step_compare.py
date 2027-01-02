"""Full Llama updates on 128 input tokens with 128, 16 or 1 target."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from llama_half_compare import fixture


def main():
    binary, *pilot = sys.argv[1:]
    arms = [("dense", binary), ("private", binary), ("native", None), ("fp32", None)]
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    run_trials(arms, "BenchmarkLlamaAdamWStep", {"dense": "Dense"}, "Private", 9,
               lambda dtype, value, mode: fixture(dtype + "-128x128x8192x2", mode, value))


def run_trials(arms, benchmark, methods, default, count, make_fixture):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 4
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, path in arms[::1 if trial % 2 else -1]:
                if path is None:
                    for case in cases:
                        dtype, kept = case.split("-")
                        if dtype == "f32" and label == "fp32":
                            continue
                        fn = make_fixture(dtype, int(kept), label)
                        assert fn().isfinite()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        assert fn().isfinite()
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                method = methods.get(label, default)
                lines = subprocess.check_output(
                    [path, "-test.run=^$", f"-test.bench=^{benchmark}$/^{method}-",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nlp",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removeprefix(method + "-")
                        if threads > 1:
                            case = case.removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == count and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
