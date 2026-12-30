"""Interleave GoAI training benchmarks with eager PyTorch CPU autograd.

Run from the repository root. Supply the four compiled nn test binaries
as absolute paths in baseline, candidate, SIMD baseline, SIMD candidate order.
"""

import csv
import subprocess
import sys
import timeit

import torch


def fixture(rows, width, dtype, gkd):
    i = torch.arange(rows * width).view(rows, width)
    x = ((i % 251 - 125).to(dtype) / 64).requires_grad_()
    y = (i % 239 - 119).to(dtype) / 64

    def run():
        q = x.softmax(-1)
        if gkd:
            p = y.softmax(-1)
            log_m = ((p + q) * 0.5).log()
            loss = (p * (p.log() - log_m) + q * (q.log() - log_m)).sum() * (0.5 / rows)
            return loss, torch.autograd.grad(loss, x)[0]
        return q, torch.autograd.grad(q, x, y)[0]

    return run


def cases():
    for r, d in ((128, 8192), (64, 128256)):
        yield f"GKDTraining/{r}x{d}", fixture(r, d, torch.float32, True)
    for name, dt in (("f32", torch.float32), ("f64", torch.float64)):
        for r, d in ((1, 32000), (32, 2048), (512, 512), (64, 128256)):
            yield f"SoftmaxTraining/{name}-{r}x{d}", fixture(r, d, dt, False)


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads", file=sys.stderr)
    variants = ("before", "after", "simd-before", "simd-after")
    binaries = dict(zip(variants, sys.argv[1:], strict=True))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for trial in range(1, 8):
        for label, binary in binaries.items():
            text = subprocess.check_output(
                [binary, "-test.run=^$", "-test.bench=^Benchmark(GKD|Softmax)Training$",
                 "-test.benchtime=6x", "-test.cpu=8", "-test.benchmem"],
                cwd="nn", text=True,
            )
            for line in text.splitlines():
                if line.startswith("Benchmark"):
                    name, _, ns, _, size, *_ = line.split()
                    writer.writerow((trial, label, name[9:].removesuffix("-8"), ns, size))
        for name, run in cases():
            run()
            ns = round(timeit.timeit(run, number=6) * 1e9 / 6)
            writer.writerow((trial, "torch", name, ns, ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
