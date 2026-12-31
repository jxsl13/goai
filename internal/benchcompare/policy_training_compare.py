"""Compare PPO and GRPO loss plus policy gradients on fixed rollouts."""

import csv
import os
import subprocess
import sys
import timeit

import torch


def training(case, mode):
    kind, length, dt = case.split("-")
    dtype = torch.float32 if dt == "f32" else torch.float64
    indices = torch.arange(int(length)) * 71

    def vector(period, shift):
        return (indices % period + shift).to(dtype) / 256

    x = vector(251, -512).requires_grad_()
    old, ref, adv = vector(227, -506), vector(239, -509), vector(197, -98)
    # A fixed advantage makes one side of the clipped surrogate redundant.
    cap = torch.where(adv >= 0, 1.2 * adv, 0.8 * adv)

    def step():
        r = (x - old).exp()
        obj = torch.minimum(r * adv, cap if mode == "cap" else r.clamp(0.8, 1.2) * adv)
        if kind == "grpo":
            delta = ref - x
            obj = obj - 0.04 * (delta.exp() - delta - 1)
        loss = -obj.mean()
        return loss, torch.autograd.grad(loss, x)[0]

    return step


def main():
    before, after, old_simd, new_simd = sys.argv[1:]
    arms = [("before", before), ("after", after), ("direct", after),
            ("simd-before", old_simd), ("simd-after", new_simd), ("simd-direct", new_simd),
            ("torch", None), ("cap", None)]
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
                        if label == "cap":
                            for a, b in zip((loss, grad), training(case, "torch")()):
                                torch.testing.assert_close(a, b)
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                bench = "Direct" if label.endswith("direct") else "Training"
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^BenchmarkPolicy{bench}$",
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
                assert len(seen) == 16 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
