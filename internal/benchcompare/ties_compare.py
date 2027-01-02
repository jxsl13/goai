"""Compare TIES merging of four fine-tuned checkpoints on CPU."""

import csv
import math
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case):
    dtype, shape, layout, percent = case.split("-")
    count, rows, cols = map(int, shape.split("x"))
    index = torch.arange(count * rows * cols).view(count, rows, cols)
    base = ((index * 73) % 251 - 125).double() / 256
    params = []
    for m in range(5):
        x = base
        if m:
            r = (index * 1103515245 + m * 1234567) & 0x7fffffff
            r = ((r ^ (r >> 11)) * 48271) & 0x7fffffff
            x = x + (r - (1 << 30)).double() / (1 << 35)
        x = x.to(DTYPES[dtype])
        params.append(x.transpose(1, 2) if layout == "transpose" else x)
    # Give PyTorch a pre-batched view of all four checkpoints.
    weights = torch.stack(params[1:])
    keep = math.ceil(rows * cols * (int(percent) / 100))

    def estimate(mode):
        dt = torch.float64 if mode == "stable" else params[0].dtype
        b = params[0].to(dt).reshape(count, -1)
        task = weights.to(dt).view(4, count, -1) - b
        if keep < rows * cols:
            mag = task.abs()
            vals, ids = mag.topk(keep, dim=-1, sorted=False)
            if mode == "stable":
                cutoff = vals.amin(-1, keepdim=True)
                above = mag > cutoff
                equal = mag == cutoff
                left = keep - above.sum(-1, keepdim=True, dtype=torch.int32)
                mask = above | (equal & (equal.cumsum(-1, dtype=torch.int32) <= left))
                task.masked_fill_(~mask, 0)
            else:
                selected = task.gather(-1, ids)
                task.zero_().scatter_(-1, ids, selected)
        elected = task.sum(0).sign()
        agree = task.sign() == elected
        denom = agree.sum(0, dtype=torch.int32).clamp_min_(1)
        delta = task.masked_fill_(~agree, 0).sum(0).div_(denom)
        return torch.add(b, delta, alpha=.9).to(params[0].dtype).view_as(params[0])

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("stable", None), ("native", None)]
    if pilot:
        arms.insert(1, ("cut", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 2
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case)
                        fn(label)
                        ns = round(timeit.timeit(lambda: fn(label), number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkTrainingTIES$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 14 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
