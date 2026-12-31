"""Compare preference loss plus policy gradients on fixed rollouts."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from pair_training_compare import training as pair_training


def training(case, mode):
    if not case.startswith("kto-"):
        return pair_training(case, mode)
    _, length, dt = case.split("-")
    n = int(length)
    indices = torch.arange(n) * 71
    dtype = torch.float32 if dt == "f32" else torch.float64
    x = ((indices % 251 - 384).to(dtype) / 128).requires_grad_(mode != "analytic")
    ref = (indices % 239 - 413).to(dtype) / 128
    desirable = indices % 2 != 0
    slopes = torch.where(desirable, -torch.ones_like(x), torch.ones_like(x)) * 0.1

    def step():
        delta = x - ref
        if mode == "torch":
            r = 0.1 * delta
            s = torch.where(desirable, -r, r).sigmoid()
        else:
            s = (slopes * delta).sigmoid()
        loss = s.mean()
        if mode == "analytic":
            return loss, (slopes * s * (1 - s) / n,)
        return loss, torch.autograd.grad(loss, (x,))

    return step


def main():
    before, after, old_simd, new_simd = sys.argv[1:]
    arms = [("before", before), ("after", after), ("direct", after),
            ("simd-before", old_simd), ("simd-after", new_simd), ("simd-direct", new_simd),
            ("torch", None), ("logsigmoid", None), ("analytic", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    count = 32
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = training(case, label)
                        loss, grads = step()
                        assert torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads)
                        if label == "analytic":
                            torch.testing.assert_close((loss, grads), training(case, "torch")())
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        variant = "presigned" if label == "logsigmoid" and case.startswith("kto-") else label
                        out.writerow((threads, trial, variant, case, count, ns, ""))
                    continue
                bench = "PreferenceDirect" if label.endswith("direct") else "(KTO|Pair)Training"
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^Benchmark{bench}$",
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
                assert len(seen) == 48 and (not cases or sorted(cases) == sorted(seen))
                cases = sorted(seen)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
