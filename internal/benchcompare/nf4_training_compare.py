"""Interleave NF4 tape, workspace, eager PyTorch decode and dense control."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import numpy as np
import torch


def matrix(h, w, seed):
    return ((torch.arange(h * w) * seed % 127 - 63).float() / 2048).reshape(h, w)


def load_base(path, d):
    with path.open("rb") as f:
        codes = torch.from_numpy(np.fromfile(f, "<f8", 16))
        packed = torch.from_numpy(np.fromfile(f, "u1", d * d // 2))
        scales = torch.from_numpy(np.fromfile(f, "<f8")).reshape(-1, 1)
    assert scales.numel() * 64 == d * d

    def decode():
        indices = torch.stack((packed & 15, packed >> 4), dim=1).reshape(-1, 64)
        return (codes[indices.long()] * scales).float().reshape(d, d)

    return decode


def make_step(directory, m, d, r, mode, dense):
    x = matrix(m, d, 1).requires_grad_(mode != "adapter")
    layers, params = [], []
    for i in range(2 if mode == "stack" else 1):
        decode = load_base(directory / f"d{d}-l{i}.nf4", d)
        a = matrix(d, r, 3 + i).requires_grad_()
        b = matrix(r, d, 5 + i).requires_grad_()
        layers.append((decode() if dense else decode, a, b))
        params.extend((a, b))
    if x.requires_grad:
        params.append(x)

    def step():
        y = x
        for base, a, b in layers:
            w = base if dense else base()
            y = torch.add(y @ w, (y @ a) @ b, alpha=2)
        return torch.autograd.grad(y, params, torch.ones_like(y))

    return step


def main():
    compare_reuse = sys.argv[1] == "--compare-reuse"
    cpu, blas, directory, *previous = sys.argv[2:] if compare_reuse else sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations",
                  "ns_per_op", "bytes_per_op", "allocs_per_op"))
    arms = [("cpu", cpu), ("blas", blas)]
    arms = [(name, impl, binary) for name, binary in arms for impl in ("tape", "reuse")]
    if previous:
        old_cpu, old_blas = previous
        arms = [("cpu", "previous", old_cpu), ("blas", "previous", old_blas)] + arms
        if compare_reuse:
            arms += [("cpu", "previous-reuse", old_cpu), ("blas", "previous-reuse", old_blas)]
    arms += [("torch", impl, None) for impl in ("decode", "dense")]
    count = 10
    for threads in (1, 8):
        torch.set_num_threads(threads)
        steps = {
            (impl, f"m{m}-d{d}-r{r}-{mode}"):
                make_step(Path(directory), m, d, r, mode, impl == "dense")
            for m, d, r in [(16, 1024, 8), (64, 512, 16)]
            for mode in ("adapter", "input", "stack") for impl in ("decode", "dense")
        }
        for trial in range(1, 9):
            for name, impl, binary in arms[::1 if trial % 2 else -1]:
                label = f"{name}-{impl}"
                if binary is None:
                    for (kind, case), step in steps.items():
                        if kind == impl:
                            step()
                            ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                            out.writerow((threads, trial, label, case, count, ns, "", ""))
                    continue
                method = {"previous": "tape", "previous-reuse": "reuse"}.get(impl, impl)
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^BenchmarkNF4Training$/^{name}$/^{method}$",
                     f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = set()
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        bench, _, ns, _, size, _, allocs, *_ = line.split()
                        case = bench.split("/")[-1].removesuffix(f"-{threads}")
                        seen.add(case)
                        out.writerow((threads, trial, label, case, count, ns, size, allocs))
                assert seen == {key[1] for key in steps}
                sys.stdout.flush()


if __name__ == "__main__":
    main()
