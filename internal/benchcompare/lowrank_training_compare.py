"""Time BenchmarkLowRankTraining against eager PyTorch on the same inputs."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from adapter_compare import matrix


def make_step(m, d, rank, dx):
    x = matrix(m, d).requires_grad_(dx)
    w = matrix(d, d)
    a = matrix(d, rank).requires_grad_()
    b = matrix(rank, d).requires_grad_()
    params = (a, b, x) if dx else (a, b)

    def step():
        y = torch.add(x @ w, (x @ a) @ b, alpha=2)
        return torch.autograd.grad(y, params, torch.ones_like(y))

    return step


def main():
    workspace = sys.argv[1] == "--workspace"
    before, after = sys.argv[2:] if workspace else sys.argv[1:]
    shapes = [(16, 1024, 8), (64, 512, 16), (128, 256, 8), (32, 512, 32)]
    tape = "BenchmarkLowRankTraining"
    if workspace:
        # Compare each backend to its own tape on the same revision.
        arms = [("cpu", before, tape), ("workspace", before, "BenchmarkLowRankWorkspace"),
                ("blas", after, "BenchmarkBLASLowRankTraining"),
                ("blas-workspace", after, "BenchmarkBLASLowRankWorkspace")]
    else:
        arms = [("before", before, tape), ("after", after, tape)]
    arms.append(("torch", None, None))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations",
                  "ns_per_op", "bytes_per_op", "allocs_per_op"))
    count = 100
    for threads in (1, 8):
        torch.set_num_threads(threads)
        steps = {
            f"m{m}-d{d}-r{r}-dx{str(dx).lower()}": make_step(m, d, r, dx)
            for m, d, r in shapes for dx in (False, True)
        }
        for trial in range(1, 9):
            for label, binary, bench in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case, step in steps.items():
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^{bench}$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = set()
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.add(case)
                        out.writerow((threads, trial, label, case, count, ns, size, allocs))
                assert seen == steps.keys()
                sys.stdout.flush()


if __name__ == "__main__":
    main()
