"""Interleave CPU activation and complete routed expert training steps."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F

from moe_routed_compare import make_step


def activation(name, n):
    i = torch.arange(n)
    x = ((i * 71 % 239 - 119).float() / 32).requires_grad_()
    seed = (i * 31 % 197 - 98).float() / 128
    op = {"silu": F.silu, "softplus": F.softplus, "sigmoid": torch.sigmoid}[name]

    def step():
        y = op(x)
        return y, torch.autograd.grad(y, (x,), seed)[0]

    return step


def main():
    before, after, directory = sys.argv[1:]
    models = sorted(Path(directory).glob("t*-d*-e*-k*.safetensors"))
    assert models
    arms = [("before", before), ("after", after), ("torch", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations",
                  "ns_per_op", "bytes_per_op", "allocs_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        routed = {p.stem: make_step(p) for p in models}
        acts = {f"{op}-{n}": activation(op, n) for op in ("silu", "sigmoid", "softplus")
                for n in (2048, 8192, 262144, 1048576)}
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                for bench, steps, count in (("ActivationTraining", acts, 12), ("RoutedMoE", routed, 5)):
                    if binary is None:
                        for case, step in steps.items():
                            step()
                            ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                            out.writerow((threads, trial, label, case, count, ns, "", ""))
                        continue
                    lines = subprocess.check_output(
                        [binary, "-test.run=^$", f"-test.bench=^Benchmark{bench}$",
                         f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                        cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                    )
                    seen = set()
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            name, _, ns, _, size, _, allocs, *_ = line.split()
                            case = name.split("/")[1].removesuffix(f"-{threads}")
                            seen.add(case)
                            out.writerow((threads, trial, label, case, count, ns, size, allocs))
                    assert seen == steps.keys()
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
