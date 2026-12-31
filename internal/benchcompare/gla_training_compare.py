"""Supply absolute nn test binary paths before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch


def training(case, mode):
    shape, kind = case.split("-")
    length, kd, vd = map(int, shape.split("x"))
    dtype = torch.float32 if kind == "f32" else torch.float64

    def matrix(width, period, shift):
        i = torch.arange(length * width).view(length, width)
        return (i * 71 % period + shift).to(dtype) / 256

    inputs = (matrix(kd, 251, -125), matrix(kd, 239, -119),
              matrix(vd, 233, -116), matrix(kd, 13, 244))
    q, k, v, gate = (x.requires_grad_() for x in inputs)
    seed = matrix(vd, 227, -113)
    initial = torch.ones_like(gate[:1])

    def step():
        # The fixture has positive gates and finite cumulative products.
        # Factoring the gate prefix out of each state permits two
        # vectorized formulations with the same four derivatives.
        scale = torch.cat((initial, gate[1:])).cumprod(0)
        query, key = q * scale, k / scale
        if mode == "dense":
            y = (query @ key.t()).tril() @ v
        else:
            state = (key[:, :, None] * v[:, None, :]).cumsum(0)
            y = (query[:, :, None] * state).sum(1)
        return y, torch.autograd.grad(y, inputs, seed)

    return step


def main():
    variants = ("before", "after", "simd-before", "simd-after")
    arms = list(zip(variants, sys.argv[1:], strict=True)) + [("dense", None), ("prefix", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                count = 2 if label.endswith("before") else 8
                if binary is None:
                    for case in cases:
                        step = training(case, label)
                        y, grads = step()
                        assert all(torch.isfinite(x).all() for x in (y, *grads))
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkGLATraining$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, count, ns, size))
                assert len(seen) == 12 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
