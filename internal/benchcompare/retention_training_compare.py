"""Interleave baseline, updated and updated SIMD autograd binaries with PyTorch."""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F


def training(case, block, dtype=torch.float32):
    length, kd, vd = map(int, case.split("x"))
    gamma = 0.96875

    def matrix(width, period):
        i = torch.arange(length * width).view(length, width)
        return (i * 71 % period - period // 2).to(dtype) / 512

    q, k, v = (matrix(width, period).requires_grad_()
               for width, period in ((kd, 251), (kd, 239), (vd, 233)))
    grad = matrix(vd, 227)

    def mask(n, stride, shift):
        i = torch.arange(n)
        lag = i[:, None] - i[None, :] - shift
        return (gamma ** (lag.clamp_min(0) * stride).double()).masked_fill(lag < 0, 0).to(dtype)

    if block == -1:
        # Keep the prefix scale finite for long FP32 sequences. At the
        # start of each chunk the previous state decays one more step.
        span = min(1024, length)
        scale = (gamma ** torch.arange(span, dtype=torch.float64)).to(dtype)
        inverse = scale.reciprocal()

        def forward():
            state = None
            chunks = []
            for start in range(0, length, span):
                end = min(start + span, length)
                n = end - start
                key = k[start:end].t() * inverse[:n]
                value = v[start:end].t()
                prefix = (key[:, None, :] * value[None, :, :]).cumsum(-1)
                if state is not None:
                    prefix = prefix + state * gamma
                states = prefix * scale[:n]
                state = states[..., -1:]
                chunks.append((states * q[start:end].t()[:, None, :]).sum(0).t())
            return torch.cat(chunks).contiguous()
    elif not block:
        decay = mask(length, 1, 0)

        def forward():
            return ((q @ k.t()) * decay) @ v
    else:
        count = (length + block - 1) // block
        decay = mask(block, 1, 0)
        transfer = mask(count, block, 1)
        pos = torch.arange(block, dtype=torch.float64)
        query_scale = (gamma ** (pos + 1)).to(dtype)[:, None]
        key_scale = (gamma ** (block - 1 - pos)).to(dtype)[:, None]

        def chunks(x):
            if count * block != length:
                x = F.pad(x, (0, 0, 0, count * block - length))
            return x.view(count, block, -1)

        def forward():
            a, b, c = chunks(q), chunks(k), chunks(v)
            local = ((a @ b.transpose(1, 2)) * decay) @ c
            states = (b * key_scale).transpose(1, 2) @ c
            history = (transfer @ states.flatten(1)).view(count, kd, vd)
            return (local + (a * query_scale) @ history).view(-1, vd)[:length]

    def step():
        y = forward()
        return y, torch.autograd.grad(y, (q, k, v), grad)

    return step


def main():
    before, after, simd = sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "iterations", "ns_per_op", "bytes_per_op"))
    arms = [("before", before), ("after", after), ("simd", simd),
            ("torch", 0), ("torch32", 32), ("torch64", 64), ("torch128", 128), ("prefix", -1)]
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                count = 2 if label in ("before", "torch", "prefix") else 8
                if isinstance(binary, int):
                    for case in cases:
                        step = training(case, binary)
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, count, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkRetentionTraining$",
                     f"-test.benchtime={count}x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="autograd", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, count, ns, size))
                assert len(seen) == 9 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
