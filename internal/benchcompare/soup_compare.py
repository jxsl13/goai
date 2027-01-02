"""Compare CPU checkpoint means and greedy selection with fixed scores."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case):
    kind, dtype, checkpoints, shape, layout = case.split("-")
    count, rows, cols = map(int, shape.split("x"))
    index = torch.arange(rows * cols).view(1, rows, cols) + torch.arange(count)[:, None, None]
    models = []
    for m in range(int(checkpoints)):
        x = (((index + m * 13) % 251 - 125).float() / 256).to(DTYPES[dtype])
        models.append(x.transpose(1, 2) if layout == "transpose" else x)

    def estimate(mode):
        # Batch matching parameter shapes together. A candidate is a fresh
        # tensor even if its score ties the previous score.
        dt = torch.float64 if mode == "fp64" else models[0].dtype
        if mode == "reuse" and kind == "uniform":
            return torch.stack(models).mean(dim=0)
        total = torch.zeros(models[0].shape, dtype=dt)
        if mode == "reuse":
            trial = torch.empty_like(total)
            accepted = 0
            for i, x in enumerate(models):
                torch.add(total, x, out=trial)
                candidate = trial.mul(1 / (accepted + 1))
                if kind == "accept" or i % 2 == 0:
                    total, trial = trial, total
                    accepted += 1
                del candidate
            return total.mul_(1 / accepted)
        if kind == "uniform":
            for x in models:
                total.add_(x)
            return total.mul_(1 / len(models)).to(models[0].dtype)
        accepted = 0
        for i, x in enumerate(models):
            trial = total + x
            candidate = trial.mul(1 / (accepted + 1)).to(models[0].dtype)
            if kind == "accept" or i % 2 == 0:
                total = trial
                accepted += 1
            del candidate
        return total.mul_(1 / accepted).to(models[0].dtype)

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("fp64", None), ("native", None), ("reuse", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 2
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case)
                        fn(label)
                        ns = round(timeit.timeit(lambda: fn(label), number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkTrainingSoup$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 24 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
