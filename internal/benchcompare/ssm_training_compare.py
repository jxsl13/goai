"""Supply absolute autograd test binaries before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F


def scan(u, delta, a, b, c, skip, wide, chunk):
    # The transition is constant over time. Within each chunk factor
    # exp(A * prefix(delta)) out of the recurrence. Reset the exponent
    # at boundaries and carry only the prior state to bound the range.
    dtype = u.dtype
    if wide:
        u, delta, a, b, c, skip = (x.double() for x in (u, delta, a, b, c, skip))
    carry = None
    outputs = []
    for start in range(0, len(u), chunk):
        r = slice(start, start + chunk)
        dt = delta[r].t().contiguous()
        scale = a[..., None] * dt.cumsum(-1)[:, None, :]
        drive = (dt * u[r].t())[:, None, :] * b[r].t()
        state = (drive * (-scale).exp()).cumsum(-1)
        if carry is not None:
            state = state + carry
        state = state * scale.exp()
        carry = state[..., -1:]
        outputs.append((state * c[r].t()).sum(1).t() + skip * u[r])
    return (outputs[0] if len(outputs) == 1 else torch.cat(outputs)).to(dtype).contiguous()


def training(case, wide):
    suite, name = case.split("/")
    mode = name.split("-")[-1]
    dtype = torch.float64 if mode == "fp64" else torch.float32
    param = torch.float32 if mode == "fp32" else torch.float64

    def matrix(rows, cols, period, shift, dt=dtype):
        i = torch.arange(rows * cols).view(rows, cols)
        return ((i * 71 % period + shift).to(dt) / 128)

    if suite == "SelectiveTraining":
        l, d, n = map(int, name.split("-")[0].split("x"))
        inputs = [matrix(l, d, 251, -125), matrix(l, d, 13, 1), matrix(d, n, 59, -64, param),
                  matrix(l, n, 101, -50), matrix(l, n, 103, -51),
                  (torch.arange(d) % 17 - 8).to(param) / 32]
        g = matrix(l, d, 233, -116)

        def forward():
            return scan(*inputs, wide, l)
    else:
        assert suite == "MambaTraining"
        shapes = [(128, 4), (128,), (128, 16), (128,)]
        for r, c in ((64, 128), (64, 128), (128, 4), (128, 16), (128, 16), (4, 128), (128, 64)):
            shapes.extend(((r, c), (c,)))
        inputs = []
        for j, shape in enumerate(shapes):
            i = torch.arange(torch.Size(shape).numel()).view(shape)
            vals = (i * 17 + j * 31) % 251 - 125
            inputs.append(vals.to(param if j in (2, 3) else dtype) / 2048)
        inputs.append(matrix(128, 64, 251, -125))
        g = matrix(128, 64, 233, -116)

        def forward():
            w, bias, alog, skip, *params, x = inputs

            def project(i, z):
                return torch.addmm(params[2*i+1], z, params[2*i])

            z = project(0, x).t().unsqueeze(0)
            h = F.silu(F.conv1d(F.pad(z, (3, 0)), w[:, None], bias, groups=128)[0].t())
            dt = F.softplus(project(5, project(2, h)))
            y = scan(h, dt, -alog.exp(), project(3, h), project(4, h), skip, wide, 32)
            return project(6, y * F.silu(project(1, x)))

    for x in inputs:
        x.requires_grad_()

    def step():
        y = forward()
        return y, torch.autograd.grad(y, inputs, g)

    return step


def main():
    variants = ["before", "after", "simd-before", "simd-after"]
    arms = list(zip(variants, sys.argv[1:], strict=True)) + [("torch", None), ("torch-f64", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    cases = []
    for threads in (1, 8):
        torch.set_num_threads(threads)
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = training(case, label == "torch-f64")
                        y, grads = step()
                        assert all(torch.isfinite(x).all() for x in (y, *grads))
                        ns = round(timeit.timeit(step, number=3) * 1e9 / 3)
                        out.writerow((threads, trial, label, case, ns, ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^Benchmark(Selective|Mamba)Training$",
                     "-test.benchtime=3x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="autograd", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, *_ = line.split()
                        case = name[9:].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size))
                assert len(seen) == 14 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
