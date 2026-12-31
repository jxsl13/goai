"""Pass CPU before/after test binaries, then nn before/after (absolute paths)."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from supervised_compare import projected


def operation(case):
    name, shape = case.split("/")[:2]
    if name == "ProjectedLoss":
        return projected(shape, True)

    def matrix(r, c, p):
        i = torch.arange(r*c, dtype=torch.int32)
        return ((i % p - p//2).float()/1024).view(r, c)

    m, k, n = map(int, shape.split("x"))
    if name == "LogitGradient":
        a, b = matrix(m, k, 251), matrix(n, k, 239).t()
    else:
        assert name == "HeadGradient"
        a, b = matrix(k, m, 251).t(), matrix(k, n, 239)
    return lambda: a @ b


def main():
    old, new, nn_old, nn_new = sys.argv[1:]
    suites = [
        ("backend/cpu", old, new, "^Benchmark(LogitGradient|HeadGradient)$", 30),
        ("nn", nn_old, nn_new, "^BenchmarkProjectedLoss$/^n(2048-k8|512-k16)-.*/^select$", 4),
    ]
    compare(suites, operation)


def compare(suites, operation):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for cwd, before, after, bench, count in suites:
            cases = []
            for trial in range(1, 9):
                arms = [("before", before), ("after", after), ("torch", None)]
                if trial % 2 == 0:
                    arms.reverse()
                for label, binary in arms:
                    if binary is None:
                        for case in cases:
                            step = operation(case)
                            step()
                            ns = round(timeit.timeit(step, number=10) * 1e8)
                            out.writerow((threads, trial, label, case, ns, ""))
                        continue
                    lines = subprocess.check_output(
                        [binary, "-test.run=^$", "-test.bench=" + bench,
                         "-test.benchtime=10x", f"-test.cpu={threads}", "-test.benchmem"],
                        cwd=cwd, text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                    )
                    seen = []
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            name, _, ns, _, size, *_ = line.split()
                            case = name.removeprefix("Benchmark").removesuffix(f"-{threads}")
                            seen.append(case)
                            out.writerow((threads, trial, label, case, ns, size))
                    assert len(seen) == count and (not cases or seen == cases)
                    cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
