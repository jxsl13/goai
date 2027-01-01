"""Interleave CPU FP16 or BF16 conversions and optimizer steps."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES, fixture as optimizer


def conversion(case):
    op, kind, size = case.split("-")
    i = torch.arange(int(size))
    words = (0x3400 + i % 1024) | ((i % 2) << 15)
    if kind == "tiny":
        words &= 0x83ff
    if kind == "sparse":
        words[i % 4 != 0] = 0
    if kind == "special":
        words[::257] = 0x7c01
    src = words.short().view(torch.float16)
    if op == "narrow":
        src = src.float()
    dst = torch.empty_like(src, dtype=torch.float32 if op == "widen" else torch.float16)
    return lambda: dst.copy_(src)


def bf16_conversion(case):
    _, kind, size = case.split("-")
    i = torch.arange(int(size))
    bits = 0x3e000000 | ((i * 7919) & 0x7fffff) | ((i % 2) << 31)
    if kind == "tiny":
        bits &= 0x807fffff
    if kind == "sparse":
        bits[i % 4 != 0] = 0
    if kind == "ties":
        bits = (bits & 0xffff0000) | 0x8000
    if kind == "special":
        bits[::257] = 0x7f800001
    src = bits.int().view(torch.float32)
    dst = torch.empty_like(src, dtype=torch.bfloat16)
    return lambda: dst.copy_(src)


def native_optimizer(case, *, tensor_momentum=False):
    # This control uses parameter-precision state. Include
    # conversion of FP32 gradients inside the timed update.
    kind, pd, gd, shape, *layout = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    grad = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
    if layout:
        grad = grad.t()
    lr = 1 / 1024
    if kind == "sgd":
        return lambda: p.add_(grad, alpha=-lr)
    if kind == "momentum" and tensor_momentum:
        # The fused BF16 CPU kernel intermittently raised SIGBUS on M2 Pro.
        velocity = torch.zeros_like(p)

        def momentum():
            velocity.mul_(0.9).add_(grad)
            return p.add_(velocity, alpha=-lr)

        return momentum
    if kind == "lion":
        m = torch.zeros_like(p)
        direction = torch.empty_like(p)

        def lion():
            torch.mul(m, 0.9, out=direction)
            direction.add_(grad, alpha=0.1).sign_().add_(p, alpha=0.01)
            p.add_(direction, alpha=-lr)
            m.mul_(0.99).add_(grad, alpha=0.01)
            return p

        return lion

    p.grad = grad if grad.dtype == p.dtype and grad.is_contiguous() else torch.empty_like(p)
    if kind == "adamw":
        opt = torch.optim.AdamW([p], lr=lr, weight_decay=0.01, fused=True)
    else:
        opt = torch.optim.SGD([p], lr=lr, momentum=0.9, fused=True)

    def update():
        if p.grad is not grad:
            p.grad.copy_(grad)
        opt.step()
        return p

    return update


def main():
    sgd = sys.argv[1] == "--bf16-sgd"
    adamw = sys.argv[1] == "--adamw"
    bf16 = sys.argv[1] == "--bf16"
    if sgd or adamw:
        opt_before, opt_after = sys.argv[2:]
        before, after = opt_before, opt_after
    else:
        before, after, opt_before, opt_after = sys.argv[2:6] if bf16 else sys.argv[1:]
    arms = [("before", before, opt_before), ("after", after, opt_after),
            ("torch", None, None)]
    if bf16:
        arms.insert(1, ("integer", sys.argv[6], sys.argv[7]))
    if bf16 or sgd or adamw:
        arms.append(("native", None, None))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, half, nn in arms[::1 if trial % 2 else -1]:
                if half is None:
                    for case in cases:
                        if case.startswith(("widen-", "narrow-")):
                            if label == "native":
                                continue
                            fn = bf16_conversion(case) if bf16 else conversion(case)
                            count = max(32, 16000000 // int(case.split("-")[-1]))
                        else:
                            if label == "native":
                                fn = native_optimizer(case, tensor_momentum=sgd)
                            else:
                                fn = optimizer(case)
                            count = 12
                        fn()
                        ns = timeit.timeit(fn, number=count) * 1e9 / count
                        out.writerow((threads, trial, label, case, round(ns, 2), "", ""))
                    continue
                seen = []
                suffix = "^[^-]+-bf16-" if bf16 else ".*-f16-"
                jobs = [(nn, "nn", "^BenchmarkMixedOptimizerStep$/" + suffix, "12x")]
                if sgd:
                    jobs = [(nn, "nn", "^BenchmarkBF16SGD$", "12x")]
                elif adamw:
                    jobs = [(nn, "nn", "^BenchmarkAdamWPrecision$", "12x")]
                elif threads == 1:
                    name = "BF16Narrow" if bf16 else "HalfConvert"
                    jobs.append((half, "internal/half", f"^Benchmark{name}$", "50ms"))
                for exe, cwd, bench, duration in jobs:
                    lines = subprocess.check_output(
                        [exe, "-test.run=^$", f"-test.bench={bench}",
                         f"-test.benchtime={duration}", "-test.benchmem"], cwd=cwd,
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            name, _, ns, _, size, _, allocs, *_ = line.split()
                            case = name.split("/")[1].removesuffix(f"-{threads}")
                            seen.append(case)
                            out.writerow((threads, trial, label, case, ns, size, allocs))
                expected = 8 + ((15 if bf16 else 24) if threads == 1 else 0)
                if sgd or adamw:
                    expected = 16 if sgd else 14
                assert len(seen) == expected and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
