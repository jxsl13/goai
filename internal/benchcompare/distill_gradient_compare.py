"""Pass absolute nn binary paths before/after, then SIMD before/after."""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F


def operations(case):
    name, shape = case.split("/")
    rows, width = map(int, shape.split("x"))
    dtype = torch.float64 if name.endswith("64") else torch.float32
    i = torch.arange(rows * width, dtype=torch.int32).reshape(rows, width)

    def logits(period):
        x = (i % period - period // 2).to(dtype) / 64
        if name.endswith("Padded"):
            return F.pad(x, (0, 64))[:, :width]
        return x

    student, teacher = logits(251), logits(239)
    train = student.detach().requires_grad_()

    def autograd():
        loss = 4 * F.kl_div(F.log_softmax(train / 2, dim=-1),
                            F.softmax(teacher / 2, dim=-1), reduction="batchmean")
        return loss, torch.autograd.grad(loss, train)

    def direct():
        p = F.softmax(teacher / 2, dim=-1)
        log_q = F.log_softmax(student / 2, dim=-1)
        loss = 4 * F.kl_div(log_q, p, reduction="batchmean")
        return loss, log_q.exp().sub_(p).mul_(2 / rows)

    return autograd, direct


def main():
    torch.set_num_threads(8)
    old, new, simd_old, simd_new = sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    arms = [("before", old, "Training(64)?|Padded"),
            ("tape", new, "Training(64)?|Padded"), ("direct", new, "Direct(64|Padded)?"),
            ("simd-before", simd_old, "Training(64)?|Padded"),
            ("simd-tape", simd_new, "Training(64)?|Padded"),
            ("simd-direct", simd_new, "Direct(64|Padded)?"), ("torch", None, "")]
    cases = []
    for trial in range(1, 9):
        for label, binary, regex in arms[::1 if trial % 2 else -1]:
            if binary is None:
                for case in cases:
                    steps = operations(case)
                    for method, step in list(zip(("torch", "torch-direct"), steps))[::1 if trial % 2 else -1]:
                        step()
                        ns = round(timeit.timeit(step, number=4) * 1e9 / 4)
                        out.writerow((trial, method, case, ns, ""))
                continue
            lines = subprocess.check_output(
                [binary, "-test.run=^$", f"-test.bench=^BenchmarkDistill({regex})$",
                 "-test.benchtime=4x", "-test.cpu=8", "-test.benchmem"],
                cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS="8"),
            )
            seen = []
            for line in lines.splitlines():
                if line.startswith("Benchmark"):
                    name, _, ns, _, size, *_ = line.split()
                    case = name[9:].removesuffix("-8").replace("DirectPadded", "Padded").replace("Direct", "Training")
                    seen.append(case)
                    out.writerow((trial, label, case, ns, size))
            assert len(seen) == 6 and (not cases or sorted(cases) == sorted(seen))
            cases = seen
            sys.stdout.flush()


if __name__ == "__main__":
    main()
