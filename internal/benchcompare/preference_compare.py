"""Interleave BLAS-tagged nn binaries before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from gkd_compare import fixture
from token_logprobs_compare import cases


def torch_cases():
    for rows, width in ((32, 4096), (128, 32000), (64, 128256)):
        for padding in (0, 64):
            prefix = "PaddedPreference" if padding else "PreferenceLogProbs"
            for op, mode, run in cases(rows, width, padding):
                yield "torch-" + op, f"{prefix}/{rows}x{width}/{mode}", run
    for rows, width in ((128, 8192), (64, 128256)):
        yield "torch", f"BLASGKD/{rows}x{width}", fixture(rows, width, torch.float32, True)


def main():
    torch.set_num_threads(8)
    variants = ("before", "after", "simd-before", "simd-after")
    binaries = list(zip(variants, sys.argv[1:], strict=True))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    names = []
    for trial in range(1, 9):
        arms = binaries + [("torch", None)]
        for label, binary in arms[::1 if trial % 2 else -1]:
            if binary is None:
                for method, case, run in torch_cases():
                    run()
                    ns = round(timeit.timeit(run, number=4) * 1e9 / 4)
                    writer.writerow((trial, method, case, ns, ""))
                continue
            text = subprocess.check_output(
                [binary, "-test.run=^$", "-test.bench=^Benchmark(PreferenceLogProbs|BLASPreference|PaddedPreference|BLASGKD)$",
                 "-test.benchtime=4x", "-test.cpu=8", "-test.benchmem"],
                cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS="8"),
            )
            seen = []
            for line in text.splitlines():
                if line.startswith("Benchmark"):
                    name, _, ns, _, size, *_ = line.split()
                    case = name[9:].removesuffix("-8")
                    seen.append(case)
                    writer.writerow((trial, label, case, ns, size))
            assert len(seen) == 29 and (not names or names == seen)
            names = seen
            sys.stdout.flush()


if __name__ == "__main__":
    main()
