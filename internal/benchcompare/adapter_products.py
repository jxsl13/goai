"""Interleave prepared adapter updates and their individual FP32 products."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch

from adapter_batch_compare import fixture


def main():
    directory, before, after, *pilots = sys.argv[1:]
    arms = [("before", before), ("after", after)]
    if pilots:
        arms.insert(1, ("pilot", pilots[0]))
    arms.append(("torch", None))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 128
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, path in arms[::1 if trial % 2 else -1]:
                if path is None:
                    for case in cases:
                        if "/" in case:
                            continue
                        fn = fixture(Path(directory), case)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        assert fn().isfinite().all()
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                seen = []
                for pattern in ("^BenchmarkAdapterProducts$", "^BenchmarkPreparedAdapter$/cpu/Reuse"):
                    lines = subprocess.check_output(
                        [path, "-test.run=^$", f"-test.bench={pattern}",
                         f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            bench, _, ns, _, size, _, allocs, *_ = line.split()
                            case = bench.split("/", 1)[1].removeprefix("cpu/Reuse/")
                            if threads > 1:
                                case = case.removesuffix(f"-{threads}")
                            seen.append(case)
                            out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 29 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
