"""Supply absolute nn test binary paths before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch


def training(case, mode):
    shape, kind, gated = case.split("-")
    length, kd, vd = map(int, shape.split("x"))
    dtype = torch.float32 if kind == "f32" else torch.float64
    block = min(length, int(mode[5:]) if mode != "torch" else length)
    count = length // block
    assert block * count == length

    def matrix(width, period, shift):
        i = torch.arange(length * width).view(length, width)
        return (i * 71 % period + shift).to(dtype) / 256

    inputs = [matrix(kd, 251, -125), matrix(kd, 239, -119),
              matrix(vd, 233, -116), matrix(1, 113, 96)]
    if gated == "true":
        inputs.append(matrix(1, 13, 244))
    for x in inputs:
        x.requires_grad_()
    seed = matrix(vd, 227, -113)

    def norm(x):
        return x / ((x * x).sum(-1, keepdim=True) + 1e-12).sqrt()

    def step():
        q, k, v, beta = inputs[:4]
        q, k = norm(q).view(count, block, kd), norm(k).view(count, block, kd)
        v, beta = v.view(count, block, vd), beta.view(count, block, 1)
        key = k
        if gated == "true":
            alpha = inputs[4]
            # Each block starts with the decay of the incoming state.
            # The first decay of the entire sequence is unused.
            gates = torch.cat((torch.ones_like(alpha[:1]), alpha[1:]))
            scale = gates.view(count, block, 1).cumprod(1)
            key, q, k = key / scale, q * scale, k * scale
        kt = key.transpose(1, 2)
        system = ((k * beta) @ kt).tril(-1)
        scores = (q @ kt).tril()
        rhs = v * beta if count == 1 else torch.cat((v * beta, k * beta), dim=2)
        solved = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        if count == 1:
            y = (scores @ solved)[0]
        else:
            writes, read = solved.split((vd, kd), dim=2)
            result = []
            state = None
            for i in range(count):
                update = writes[i] if state is None else writes[i] - read[i] @ state
                local = scores[i] @ update
                result.append(local if state is None else local + q[i] @ state)
                if i + 1 < count:
                    memory = kt[i] @ update
                    state = memory if state is None else state + memory
                    if gated == "true":
                        state = state * scale[i, -1]
            y = torch.cat(result)
        return y, torch.autograd.grad(y, inputs, seed)

    return step


def main():
    variants = ("before", "after", "simd-before", "simd-after")
    arms = list(zip(variants, sys.argv[1:], strict=True)) + [(name, None) for name in ("torch", "torch32", "torch64", "torch128")]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                count = int(os.environ.get("GOAI_DELTA_CALLS", 2 if label.endswith("before") else 8))
                if binary is None:
                    for case in cases:
                        step = training(case, label)
                        y, grads = step()
                        assert all(torch.isfinite(x).all() for x in (y, *grads))
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkDeltaTraining$",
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
                assert len(seen) == 20 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
