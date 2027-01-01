"""Interleave full GPT steps and vocabulary gradient CPU benchmarks."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch

from cpu_adamw_compare import measure
from logit_gradient_compare import operation


def main():
    old, new, gpt_old, gpt_new, accel_old, accel_new, fixtures = sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op", "first_loss"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        arms = [("before", old, gpt_old), ("after", new, gpt_new)]
        if threads == 8:
            arms.extend([("accel-before", None, accel_old), ("accel-after", None, accel_new)])
        arms.append(("torch", None, None))
        cases = []
        for trial in range(1, 9):
            for label, cpu, session in arms[::1 if trial % 2 else -1]:
                if session is None:
                    for case in cases:
                        if case.startswith("GPT/"):
                            path = Path(fixtures) / (case.split("/")[1] + ".safetensors")
                            loss, ns = measure(path, 6)
                        else:
                            fn = operation(case)
                            fn()
                            loss, ns = "", timeit.timeit(fn, number=10) * 1e8
                        out.writerow((threads, trial, label, case, round(ns), "", "", loss))
                    continue
                jobs = []
                if cpu:
                    jobs.append((cpu, "backend/cpu", "^BenchmarkLogitGradient$/^(64|128|256)x", 10))
                if threads == 8:
                    jobs.append((session, "internal/benchcompare", "^BenchmarkCPUAdamWTraining$", 6))
                seen = []
                for binary, cwd, bench, count in jobs:
                    lines = subprocess.check_output(
                        [binary, "-test.run=^$", "-test.bench=" + bench,
                         f"-test.benchtime={count}x", "-test.benchmem"], cwd=cwd,
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    for line in lines.splitlines():
                        if not line.startswith("Benchmark"):
                            continue
                        fields = line.split()
                        case = fields[0].removeprefix("Benchmark").removesuffix(f"-{threads}")
                        loss = ""
                        if "first-loss" in fields:
                            loss = fields[fields.index("first-loss") - 1]
                            case = case.replace("CPUAdamWTraining/", "GPT/")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, fields[2],
                                      fields[-4], fields[-2], loss))
                if cpu:
                    assert len(seen) == (9 if threads == 8 else 5)
                    assert not cases or cases == seen
                    cases = seen
                else:
                    assert seen == [c for c in cases if c.startswith("GPT/")]
                sys.stdout.flush()


if __name__ == "__main__":
    main()
