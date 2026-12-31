"""Compare MoE router penalties plus logit gradients."""

import csv
import os
import subprocess
import sys
import timeit

import torch

def training(case, mode):
    kind, shape, dt = case.split("-")
    rows, width = map(int, shape.split("x"))
    dtype = torch.float32 if dt == "f32" else torch.float64
    indices = torch.arange(rows * width)
    x = (((indices * 71 + 7) % 251 - 125).to(dtype) / 64).reshape(rows, width)
    x.requires_grad_(mode == "torch")
    ids = torch.arange(rows) * 31 % width
    ids[::3] = 0

    def step():
        loss = 0
        if kind != "z":
            f = torch.bincount(ids, minlength=width).to(dtype) / rows
        if mode == "shared":
            peak = x.amax(1, keepdim=True)
            exps = (x - peak).exp()
            total = exps.sum(1, keepdim=True)
            p = exps / total
            lse = peak + total.log()
        else:
            if kind != "z" or mode != "torch":
                p = x.softmax(1)
            if kind != "balance":
                lse = x.logsumexp(1, keepdim=True)
        if kind != "z":
            loss = 0.01 * width * (f * p.mean(0)).sum()
        if kind != "balance":
            loss = loss + 0.001 * lse.square().mean()
        if mode == "torch":
            return loss, torch.autograd.grad(loss, (x,))
        grad = 0
        if kind != "z":
            grad = (0.01 * width / rows) * p * (f - (p @ f)[:, None])
        if kind != "balance":
            dz = (0.002 / rows) * lse * p
            grad = dz if kind == "z" else grad + dz
        return loss, (grad,)

    return step


def main():
    before, after, old_simd, new_simd = sys.argv[1:]
    arms = [("before", before), ("after", after), ("direct", after),
            ("simd-before", old_simd), ("simd-after", new_simd), ("simd-direct", new_simd),
            ("torch", None), ("shared", None), ("analytic", None)]
    if os.environ.get("GOAI_ROUTER_DIRECT_BASELINE") == "1":
        arms.insert(1, ("before-direct", before))
        arms.insert(5, ("simd-before-direct", old_simd))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    cases = []
    count = 3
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
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                bench = "RouterDirect" if label.endswith("direct") else "RouterTraining"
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
                assert len(seen) == 20 and (not cases or sorted(cases) == sorted(seen))
                cases = sorted(seen)
                sys.stdout.flush()


if __name__ == "__main__":
    main()
