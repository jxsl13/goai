"""Supply absolute nn test binary paths before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch


from delta_training_compare import training as delta


def training(case, mode):
    if case.endswith("-true"):
        return delta(case, mode)
    shape, axis = case.split("-")
    rows, width = map(int, shape.split("x"))

    def matrix(r, c, shift):
        return ((torch.arange(r * c) * 71 % 251 + shift) / 256).reshape(r, c)

    x = matrix(rows, width, -125).requires_grad_()
    y = (matrix(rows, 1, 256) if axis == "row" else matrix(1, width, 256)).requires_grad_()
    seed = matrix(rows, width, -119)

    def step():
        z = x / y
        return z, torch.autograd.grad(z, (x, y), seed)

    return step


def compare(bench, expected, local_modes, make_step):
    variants = ("before", "after", "simd-before", "simd-after")
    arms = list(zip(variants, sys.argv[1:], strict=True)) + [(name, None) for name in (*local_modes, "torch32", "torch64", "torch128")]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                count = 8
                if binary is None:
                    for case in cases:
                        if case.endswith("-true") and label not in ("torch", "torch32", "torch64", "torch128"):
                            continue
                        if not case.endswith("-true") and label not in local_modes:
                            continue
                        step = make_step(case, label)
                        y, grads = step()
                        assert all(torch.isfinite(x).all() for x in (y, *grads))
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench={bench}",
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
                assert len(seen) == expected and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    compare("^Benchmark(Division|Delta)Training$/^([0-9]+x[0-9]+-(row|feature)|(64x32x32|128x32x64|256x64x64|512x8x8)-f32-true)$",
            10, ("torch",), training)
