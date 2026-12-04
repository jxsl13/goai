"""Interleave GoAI CPU builds, NumPy and PyTorch on matching floating-point inputs."""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def python_worker(engine, shapes, out, workers, dtype):
    import numpy as np
    typ = np.float32 if dtype == "f32" else np.float64
    if engine == "pytorch":
        import torch
        torch.set_num_threads(workers)
        torch.set_num_interop_threads(1)

    def inputs(r, c, seed):
        v = (np.arange(r*c, dtype=np.uint32) + seed) * np.uint32(2654435761)
        v = (v ^ (v >> 16)) * np.uint32(2246822519)
        return ((2 * (((v >> 17) & 127).astype(np.int32) - 64) + 1).astype(typ) / 256).reshape(r, c)

    with shapes.open() as src, out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["case", "sample", "ns_per_call", "go_bytes_per_call", "sha256"])
        for shape in csv.DictReader(src):
            m, k, n = (int(shape[name]) for name in ("rows", "inner", "columns"))
            a = inputs(k, m, 13).T if shape["layout"] == "tt" else inputs(m, k, 13)
            if shape["layout"] == "nn":
                b = inputs(k, n, 14)
            elif shape["padded"] == "true":
                b = inputs(n+2, k+5, 14)[1:n+1, 2:k+2].T
            else:
                b = inputs(n, k, 14).T
            grad = inputs(m, n, 15)
            operation = shape["operation"]
            if engine == "pytorch":
                a, b = torch.from_numpy(a), torch.from_numpy(b)
                dst = torch.empty((m, n), dtype=a.dtype)
                if operation == "backward":
                    a.requires_grad_(True)
                    b.requires_grad_(True)
                    grad = torch.from_numpy(grad)

                    def run():
                        y = torch.mm(a, b)
                        return (y, *torch.autograd.grad(y, (a, b), grad))
                elif operation == "reuse":
                    def run():
                        return (torch.mm(a, b, out=dst),)
                else:
                    def run():
                        return (torch.mm(a, b),)
            elif operation == "backward":
                def run():
                    return a @ b, grad @ b.T, a.T @ grad
            elif operation == "reuse":
                dst = np.empty((m, n), dtype=typ)
                def run():
                    return (np.matmul(a, b, out=dst),)
            else:
                def run():
                    return (a @ b,)

            start = time.perf_counter()
            repeats = 0
            while repeats < 2 or time.perf_counter() - start < 0.020:
                run()
                repeats += 1
            batch = max(1, int(0.003 * repeats / (time.perf_counter() - start)))
            samples = []
            for _ in range(5):
                begin = time.perf_counter_ns()
                for _ in range(batch):
                    result = run()
                samples.append((time.perf_counter_ns() - begin) // batch)
            h = hashlib.sha256()
            for y in result:
                if engine == "pytorch":
                    y = y.detach().numpy()
                h.update(np.asarray(y, dtype="<f4" if dtype == "f32" else "<f8").tobytes())
            for i, duration in enumerate(samples, 1):
                writer.writerow([shape["case"], i, duration, "", h.hexdigest()])


def compare(args):
    shapes = args.shapes.resolve()
    with shapes.open() as f:
        cases = {s["case"] for s in csv.DictReader(f)}
    env = os.environ.copy()
    for key in ("GOMAXPROCS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = str(args.workers)
    env["GOAI_CPU_F64_SHAPES"] = str(shapes)
    go = {name: str(Path(binary).resolve()) for name, binary in (s.split("=", 1) for s in args.go)}
    native = {}
    for spec in args.blas:
        name, sep, path = spec.partition("=")
        if not sep:
            name, path = "blas", spec
        if name in go or name in native or name in ("numpy", "pytorch"):
            raise ValueError(f"duplicate engine name {name}")
        native[name] = str(Path(path).resolve())
    go.update(native)
    arms = [*go, "numpy", "pytorch"]
    expected = {}
    with tempfile.TemporaryDirectory() as td, args.output.open("w", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["campaign", "workers", "engine", "case", "sample", "ns_per_call", "go_bytes_per_call", "sha256"])
        for campaign in range(args.rounds):
            start = campaign % len(arms)
            order = arms[start:] + arms[:start]
            if (campaign // len(arms)) % 2:
                order.reverse()
            for arm in order:
                path = Path(td)/"observations.csv"
                if arm in go:
                    cmd = [go[arm], "-test.run=^TestF64TransposeCampaign$", "-test.count=1"]
                else:
                    cmd = [sys.executable, __file__, "--worker", arm, "--dtype", args.dtype, "--workers", str(args.workers), "--shapes", str(shapes), "--output", str(path)]
                subprocess.run(cmd, check=True, env={**env, "GOAI_CPU_F64_CSV": str(path),
                                                   "GOAI_CPU_MATMUL_DTYPE": args.dtype,
                                                   "GOAI_CPU_MATMUL_ROUTE": "1" if args.routed else "0",
                                                   "GOAI_CPU_MATMUL_BACKEND": "blas" if arm in native else "cpu"})
                with path.open() as f:
                    observations = list(csv.DictReader(f))
                if len(observations) != 5 * len(cases):
                    raise ValueError(f"{arm} returned {len(observations)} observations")
                for row in observations:
                    name, digest = row["case"], row["sha256"]
                    if name not in cases or expected.setdefault(name, digest) != digest:
                        raise ValueError(f"{arm} disagrees with the reference for {name}")
                    writer.writerow([campaign+1, args.workers, arm, name, row["sample"], row["ns_per_call"], row["go_bytes_per_call"], digest])
                dest.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="append", default=[], metavar="ENGINE=BINARY")
    parser.add_argument("--blas", action="append", default=[], metavar="[ENGINE=]BINARY",
                        help="Go test binary compiled with -tags blas and cgo")
    parser.add_argument("--dtype", choices=["f32", "f64"], default="f64")
    parser.add_argument("--routed", action="store_true", help="explicitly route Go forward matrix operations from the reference backend")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--worker", choices=["pytorch", "numpy"])
    parser.add_argument("--shapes", type=Path, default=Path(__file__).with_name("cpu_f64_matmul_shapes.csv"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.worker:
        python_worker(args.worker, args.shapes, args.output, args.workers, args.dtype)
    else:
        compare(args)
