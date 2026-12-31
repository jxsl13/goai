"""Interleave autograd test binaries (before, after, SIMD after, optional SIMD before) and PyTorch."""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F


def training(case, widen):
    shape, activation, parameter = case.split("-")
    n, d = map(int, shape.split("x"))
    types = {"f32": torch.float32, "f64": torch.float64}
    i = torch.arange(n*d).reshape(n, d)
    j = torch.arange(d)
    steps = torch.arange(n)[:, None]

    def matrix(period):
        return ((i * 71 % period - period // 2).to(types[activation]) / 128)

    k, v, g = (matrix(period) for period in (251, 239, 233))
    w = (1 + j % 11).to(types[parameter]) / 512
    u = (j % 17 - 8).to(types[parameter]) / 16
    inputs = tuple(x.requires_grad_() for x in (k, v, w, u))

    def step():
        # Factoring exp(-(t-1)*w) out of each row makes the off-diagonal
        # terms cumulative sums. These fixtures bound the exponents below 46.
        key, value, decay, bonus = (x.double() for x in inputs) if widen else inputs
        shifted = key + steps * decay
        weight = shifted.exp()
        diagonal = (shifted + bonus - decay).exp()
        numerator = F.pad((weight[:-1] * value[:-1]).cumsum(0), (0, 0, 1, 0))
        denominator = F.pad(weight[:-1].cumsum(0), (0, 0, 1, 0))
        out = ((numerator + diagonal * value) / (denominator + diagonal)).to(k.dtype)
        return out, torch.autograd.grad(out, inputs, g)

    return step


def main():
    before, after, simd = sys.argv[1:4]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    arms = [("before", before), ("after", after), ("simd", simd),
            ("torch", None), ("torch-f64", None)]
    wide = len(sys.argv) == 5
    if wide:
        arms.insert(2, ("simd-before", sys.argv[4]))
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = training(case, label == "torch-f64")
                        step()
                        ns = round(timeit.timeit(step, number=8) * 1e9 / 8)
                        out.writerow((threads, trial, label, case, 8, ns, ""))
                    continue
                count = 2 if label == "before" and not wide else 8
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkWKVTraining$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="autograd", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, iterations, ns, _, size, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, iterations, ns, size))
                assert len(seen) in ((16,) if wide else (10, 16)) and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
