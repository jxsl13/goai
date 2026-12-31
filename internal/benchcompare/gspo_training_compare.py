"""Compare GSPO loss plus policy gradients on fixed rollouts."""

import csv
import os
import subprocess
import sys
import timeit

import torch


def training(case, mode):
    shape, ragged, dt = case.split("-")
    groups, width = map(int, shape.split("x"))
    dtype = torch.float32 if dt == "f32" else torch.float64
    lengths = torch.full((groups,), width)
    if ragged == "true":
        lengths += (torch.arange(groups) % 8 * 2 - 7) * (width // 10)
    ids = torch.arange(groups).repeat_interleave(lengths)

    def vector(n, period, shift):
        return ((torch.arange(n) * 71 % period + shift).to(dtype) / 256)

    x = vector(groups * width, 251, -512).requires_grad_(mode == "torch")
    old = vector(groups * width, 227, -500)
    adv = vector(groups, 197, -98)
    cap = torch.where(adv >= 0, 1.0003 * adv, 0.9997 * adv)

    def step():
        delta = x - old
        if ragged == "true":
            mean = torch.segment_reduce(delta, "mean", lengths=lengths)
        else:
            mean = delta.view(groups, width).mean(1)
        raw = mean.exp() * adv
        loss = -torch.minimum(raw, cap).mean()
        if mode == "torch":
            return loss, torch.autograd.grad(loss, x)[0]
        per = torch.where(raw <= cap, raw, 0) / -groups / lengths
        if ragged == "true":
            return loss, per.index_select(0, ids)
        return loss, per[:, None].expand(groups, width).reshape(-1)

    return step


def main():
    before, after, old_simd, new_simd = sys.argv[1:]
    arms = [("before", before), ("after", after), ("direct", after),
            ("simd-before", old_simd), ("simd-after", new_simd), ("simd-direct", new_simd),
            ("torch", None), ("analytic", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    count = 8
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = training(case, label)
                        loss, grad = step()
                        assert torch.isfinite(loss) and torch.isfinite(grad).all()
                        if label == "analytic":
                            for a, b in zip((loss, grad), training(case, "torch")()):
                                torch.testing.assert_close(a, b)
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                bench = "Direct" if label.endswith("direct") else "Training"
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^BenchmarkGSPO{bench}$",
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
