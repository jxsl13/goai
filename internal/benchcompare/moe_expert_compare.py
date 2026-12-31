"""Time complete routed MoE training steps on identical exported models."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch

from moe_routed_compare import make_step


def main():
    before, after, directory = sys.argv[1:]
    models = sorted(Path(directory).glob("t*-d*-e*-k*.safetensors"))
    assert models
    arms = [("before", before), ("after", after), ("torch", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations",
                  "ns_per_op", "bytes_per_op", "allocs_per_op"))
    count = 5
    for threads in (1, 8):
        torch.set_num_threads(threads)
        steps = {path.stem: make_step(path) for path in models}
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case, step in steps.items():
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkRoutedMoE$",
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
