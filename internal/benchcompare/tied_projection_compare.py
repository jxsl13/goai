"""Compare explicit vs direct tied heads on CPU and BLAS, plus eager PyTorch.

Run from the root with the original CPU/BLAS binaries followed by the updated pair.
Use absolute paths to the four autograd test binaries.
"""

import csv
import os
import subprocess
import sys
import timeit

import torch

from shared_embedding_compare import fixture


def main():
    old_cpu, old_blas, cpu, blas = sys.argv[1:]
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads", file=sys.stderr)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for trial in range(1, 9):
        variants = [("cpu", old_cpu, cpu, ""), ("blas", old_blas, blas, "BLAS")]
        if trial % 2 == 0:
            variants.reverse()
        cases = []
        for label, old, updated, prefix in variants:
            paths = [("before", old, "TiedEmbedding"), ("explicit", updated, "TiedEmbedding"),
                     ("direct", updated, "TiedProjection")]
            if trial % 2 == 0:
                paths.reverse()
            for mode, binary, bench in paths:
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^Benchmark{prefix}{bench}$",
                     "-test.benchtime=16x", "-test.cpu=8", "-test.benchmem"],
                    cwd="autograd", text=True, env=dict(os.environ, GOMAXPROCS="8"),
                )
                names = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name.split("/")[1].removesuffix("-8")
                        names.append(case)
                        out.writerow((trial, label + "-" + mode, case, ns, size))
                assert len(names) == 2 and (not cases or cases == names)
                cases = names
        for case in cases:
            step = fixture("TiedEmbedding/" + case)
            step()
            ns = round(timeit.timeit(step, number=16) * 1e9 / 16)
            out.writerow((trial, "torch", case, ns, ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
