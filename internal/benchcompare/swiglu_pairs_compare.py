"""Time complete CPU SwiGLU forward and four gradients after warmup."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from half_projection_compare import fixture


def main():
    before, after, accelerated_before, accelerated_after = sys.argv[1:5]
    arms = [("serial", before), ("paired", after),
            ("accelerate-serial", accelerated_before),
            ("accelerate-paired", accelerated_after), ("torch", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    control = "--control" in sys.argv
    if control:
        arms = arms[2:]
    steps = 96 if control else 12
    threads = 8
    torch.set_num_threads(threads)
    cases = []
    for trial in range(1, 9):
        for label, path in arms[::1 if trial % 2 else -1]:
            if path is None:
                for case in cases:
                    fn = fixture("Training-" + case, "native")
                    fn()
                    ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                    out.writerow((threads, trial, label, case, ns, "", ""))
                continue
            accelerated = label.startswith("accelerate-")
            dtype = "f32" if accelerated else "f"
            lines = subprocess.check_output(
                [path, "-test.run=^$", f"-test.bench=^BenchmarkSwiGLUPairs$/^Workspace-{dtype}",
                 f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
            seen = []
            for line in lines.splitlines():
                if line.startswith("Benchmark"):
                    name, _, ns, _, size, _, allocs, *_ = line.split()
                    case = name.split("/")[1].removeprefix("Workspace-").removesuffix(f"-{threads}")
                    seen.append(case)
                    out.writerow((threads, trial, label, case, ns, size, allocs))
            assert len(seen) == (7 if accelerated else 14)
            if not cases:
                cases = seen
            assert seen == cases[:len(seen)]
            sys.stdout.flush()


if __name__ == "__main__":
    main()
