"""Measure float32 matrix products on PyTorch MPS or MLX using GoAI's shape file."""

import argparse
import csv
import hashlib
import time
from pathlib import Path

import numpy as np


def values(count, seed):
    v = (np.arange(count, dtype=np.uint32) + seed) * np.uint32(2654435761)
    v = (v ^ (v >> 16)) * np.uint32(2246822519)
    return (((v >> 17) & 127).astype(np.int32) - 64).astype(np.float32) / 128


def measure(engine, shape):
    m, k, n = (int(shape[key]) for key in ("rows", "inner", "columns"))
    rotate = shape["rotate_weights"] == "true"
    a = values(m * k, 13).reshape(m, k)
    bs = [values(k * n, 29 + i).reshape(k, n) for i in range(8 if rotate else 1)]
    if engine == "torch":
        import torch
        torch.set_float32_matmul_precision("highest")
        ta, tb = torch.from_numpy(a), torch.from_numpy(bs[0])
        da = ta.to("mps")
        db = [torch.from_numpy(b).to("mps") for b in bs]
        dst = torch.empty((m, n), dtype=torch.float32, device="mps")
        torch.mps.synchronize()
    else:
        import mlx.core as mx
        da, db = mx.array(a), [mx.array(b) for b in bs]
        mx.eval(da, *db)

    modes = ["host", "sync", "queue"] + (["rotating"] if rotate else [])
    for mode in modes:
        reps = (4 if m >= 2048 else 16) if mode in ("queue", "rotating") else 1

        def run():
            start = time.perf_counter_ns()
            if engine == "torch":
                if mode == "host":
                    result = torch.mm(ta.to("mps"), tb.to("mps")).cpu().numpy()
                else:
                    for i in range(reps):
                        b = db[i % len(db)] if mode == "rotating" else db[0]
                        torch.mm(da, b, out=dst)
                    torch.mps.synchronize()
                    result = dst
            elif mode == "host":
                result = np.array(mx.matmul(mx.array(a), mx.array(bs[0])))
            else:
                for i in range(reps):
                    b = db[i % len(db)] if mode == "rotating" else db[0]
                    result = mx.matmul(da, b)
                    mx.async_eval(result)
                mx.synchronize()
            return (time.perf_counter_ns() - start) // reps, result

        start = time.perf_counter()
        warmups = 0
        while warmups < 3 or time.perf_counter() - start < 0.075:
            run()
            warmups += 1
        ns = []
        for _ in range(9):
            duration, result = run()
            ns.append(duration)
        if engine == "torch" and mode != "host":
            result = result.cpu().numpy()
        digest = hashlib.sha256(np.asarray(result).tobytes()).hexdigest()
        for sample, duration in enumerate(ns, 1):
            yield m, k, n, mode, sample, duration, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["torch", "mlx"], required=True)
    parser.add_argument("--shapes", type=Path, default=Path(__file__).with_name("m2_dense_shapes.csv"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.shapes.open() as f, args.output.open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["rows", "inner", "columns", "boundary", "sample", "ns_per_product", "sha256"])
        for shape in csv.DictReader(f):
            writer.writerows(measure(args.engine, shape))
