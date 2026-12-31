"""Time DoRA training against eager PyTorch including the norm derivative."""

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
    magnitude = w.double().square().sum(dim=0).sqrt().float().requires_grad_()
    params = (a, b, magnitude, x) if dx else (a, b, magnitude)

    def step():
        direction = torch.add(w, a @ b, alpha=2)
        norm = torch.linalg.vector_norm(direction, dim=0)
        y = x @ (direction * (magnitude / norm))
        return torch.autograd.grad(y, params, torch.ones_like(y))

    return step


def main():
    before, cpu, blas, *previous_blas = sys.argv[1:]
    shapes = [(16, 1024, 8), (64, 512, 16), (128, 256, 8)]
    arms = [("previous", before, "cpu/tape"), ("cpu", cpu, "cpu/tape"),
            ("cpu-reuse", cpu, "cpu/reuse"), ("blas", blas, "blas/tape"),
            ("blas-reuse", blas, "blas/reuse"), ("torch", None, None)]
    if previous_blas:
        old_blas, = previous_blas
        arms[1:1] = [("previous-reuse", before, "cpu/reuse"),
                     ("previous-blas", old_blas, "blas/tape"),
                     ("previous-blas-reuse", old_blas, "blas/reuse")]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations",
                  "ns_per_op", "bytes_per_op", "allocs_per_op"))
    count = 10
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
                name, method = bench.split("/")
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^BenchmarkDoRATraining$/^{name}$/^{method}$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = set()
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[-1].removesuffix(f"-{threads}")
                        seen.add(case)
                        out.writerow((threads, trial, label, case, count, ns, size, allocs))
                assert seen == steps.keys()
                sys.stdout.flush()


if __name__ == "__main__":
    main()
