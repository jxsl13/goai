"""Interleave BenchmarkAccumWindow binaries and PyTorch CPU accumulation.

Run from the repository root with absolute paths to the original, portable
and optimized nn test binaries. CSV goes to stdout.
"""

import csv
import os
import subprocess
import sys
import timeit

import torch

DTYPES = {"f32": torch.float32, "f64": torch.float64,
          "f16": torch.float16, "bf16": torch.bfloat16}


def fixture(name):
    kind, dim, layout = name.split("-")
    d = int(dim)
    dt = DTYPES[kind]
    count, active = (32, 2) if layout == "sparse" else (1, 1)
    output_type = torch.float32 if layout == "sgd" else dt
    params = [torch.zeros(d, d, dtype=output_type) for _ in range(count)]
    sums = [torch.empty(d, d, dtype=torch.float64) for _ in range(active)]
    rows = d + int(layout == "offset")
    indices = torch.arange(rows * d).view(rows, d)
    batches = []
    for j in range(4):
        batch = []
        for i in range(active):
            g = (((indices * 17 + j * 31 + i * 7) % 251 - 125).float() / 1024).to(dt)
            if layout == "offset":
                g = g[1:]
            elif layout == "transpose":
                g = g.t()
            batch.append(g)
        batches.append(batch)

    def run():
        # Overwrite on first use to avoid a separate zeroing pass.
        for s, g in zip(sums, batches[0]):
            s.copy_(g)
        for batch in batches[1:]:
            for s, g in zip(sums, batch):
                s.add_(g)
        for i, s in enumerate(sums):
            # Return independent averages. Consume the accumulator on
            # the last read when the output needs a narrowing copy.
            mean = s.mul(0.25) if output_type == torch.float64 else s.mul_(0.25).to(output_type)
            if layout == "sgd":
                params[i].add_(mean, alpha=-1 / 256)

    return run


def main():
    variants = dict(zip(("before", "portable", "after"), sys.argv[1:], strict=True))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    print(torch.__version__, file=sys.stderr)
    for threads in (8, 1):
        torch.set_num_threads(threads)
        for trial in range(1, 8):
            cases = []
            for label, binary in variants.items():
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkAccumWindow$",
                     "-test.benchtime=8x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                names = []
                for line in lines.splitlines():
                    if line.startswith("BenchmarkAccumWindow/"):
                        bench, _, ns, _, size, *_ = line.split()
                        name = bench.split("/")[1].removesuffix(f"-{threads}")
                        names.append(name)
                        out.writerow((threads, trial, label, name, ns, size))
                assert names and (not cases or cases == names)
                cases = names
            for name in cases:
                run = fixture(name)
                run()
                ns = round(timeit.timeit(run, number=8) * 1e9 / 8)
                out.writerow((threads, trial, "torch", name, ns, ""))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
