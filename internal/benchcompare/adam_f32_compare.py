"""Interleave FP32 AdamW updates and complete, warmed CPU GPT training."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch

from cpu_adamw_compare import measure


def optimizer(case, steps, foreach):
    if case.startswith("Embedding/"):
        return embedding(case.split("/")[1], steps, foreach)
    count, rows, cols = map(int, case.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    params = []
    for i in range(count):
        p = ((idx + i) % 251 - 125).float() / 256
        p.grad = ((idx + i) % 239 - 119).float() / 1024
        params.append(p)
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.1, fused=not foreach, foreach=foreach)
    opt.step()
    return "", timeit.timeit(opt.step, number=steps) * 1e9 / steps


def embedding(case, steps, foreach):
    shape, active, *rotate = case.split("-")
    rows, cols = map(int, shape.split("x"))
    active = int(active)
    p = ((torch.arange(rows * cols).view(rows, cols) % 251 - 125).float() / 256)
    grad = torch.zeros_like(p)
    p.grad = grad
    ids = torch.arange(active) * 127 % rows
    values = (torch.arange(active * cols).view(active, cols) % 239 - 119).float() / 1024
    grad.index_copy_(0, ids, values)
    opt = torch.optim.AdamW([p], lr=0.001, weight_decay=0.1, fused=not foreach, foreach=foreach)
    opt.step()

    def update():
        if rotate:
            grad.index_fill_(0, ids, 0)
            ids.add_(1).remainder_(rows)
            grad.index_copy_(0, ids, values)
        opt.step()

    return "", timeit.timeit(update, number=steps) * 1e9 / steps


def main():
    embeddings = sys.argv[1] == "--embeddings"
    before, after, gpt_before, gpt_after, directory, *accel = sys.argv[2:] if embeddings else sys.argv[1:]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op", "first_loss"))
    arms = [("before", before, gpt_before), ("after", after, gpt_after),
            ("torch", None, None), ("foreach", None, None)]
    if accel:
        accel_before, accel_after = accel
        arms[2:2] = [("accel-before", None, accel_before), ("accel-after", None, accel_after)]
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary, session in arms[::1 if trial % 2 else -1]:
                if session is None:
                    for case in cases:
                        if case.startswith("GPT/"):
                            if label == "foreach":
                                continue
                            path = Path(directory) / (case.split("/")[1] + ".safetensors")
                            loss, ns = measure(path, 6)
                        else:
                            loss, ns = optimizer(case, 16 if embeddings else 64, label == "foreach")
                        out.writerow((threads, trial, label, case, round(ns), "", "", loss))
                    continue
                jobs = [(binary, "nn", "AdamWF32Precision", 64)] if binary else []
                if embeddings and binary:
                    jobs = [(binary, "nn", "AdamWEmbedding", 16)]
                if threads == 8:
                    jobs.append((session, "internal/benchcompare", "CPUAdamWTraining", 6))
                seen = []
                for exe, cwd, bench, count in jobs:
                    lines = subprocess.check_output(
                        [exe, "-test.run=^$", f"-test.bench=^Benchmark{bench}$",
                         f"-test.benchtime={count}x", "-test.benchmem"], cwd=cwd,
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    for line in lines.splitlines():
                        if not line.startswith("Benchmark"):
                            continue
                        fields = line.split()
                        case = fields[0].split("/")[1].removesuffix(f"-{threads}")
                        if bench == "AdamWEmbedding":
                            case = "Embedding/" + case
                        loss = ""
                        if "first-loss" in fields:
                            loss = fields[fields.index("first-loss") - 1]
                            case = "GPT/" + case
                        seen.append(case)
                        out.writerow((threads, trial, label, case, fields[2],
                                      fields[-4], fields[-2], loss))
                if not binary:
                    assert seen == [c for c in cases if c.startswith("GPT/")]
                    continue
                assert len(seen) == (10 if threads == 8 else 6) - int(embeddings)
                assert not cases or cases == seen
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
