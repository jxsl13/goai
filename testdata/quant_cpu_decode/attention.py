"""Compare long-cache CPUQ8K decoding with ordinary and native BLAS attention."""

import argparse
import csv
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def read_trace(directory, samples):
    with (directory / "samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = [
        (p, p + 16 * i, i + 1) for p in (32, 128, 512, 1024) for i in range(samples)
    ]
    actual = [(int(r["prefix"]), int(r["position"]), int(r["sample"])) for r in rows]
    if actual != expected or any(
        int(r["steps"]) != 16 or int(r["ns"]) <= 0 for r in rows
    ):
        raise ValueError(f"incomplete long-cache timings in {directory}")
    logits = np.fromfile(directory / "logits.f32", "<f4")
    if logits.size == 0 or logits.size % (len(rows) * 16) != 0:
        raise ValueError("incomplete vocabulary logits")
    logits = logits.reshape(len(rows), 16, -1)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite vocabulary logits")
    return rows, logits


def compare(args):
    with args.model.open("rb") as stream:
        model_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.sha256").write_text(model_sha + "\n")
    (args.output / "tokens.txt").write_bytes(args.tokens.read_bytes())
    columns = [
        "workers",
        "campaign",
        "engine",
        "prefix",
        "position",
        "steps",
        "sample",
        "ns",
        "minimum_cosine",
        "top1_matches_of_16",
        "max_abs_logit_difference",
    ]
    with (
        tempfile.TemporaryDirectory() as td,
        (args.output / "samples.csv").open("w", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for workers in args.workers:
            env = dict(os.environ, GOAI_QUANT_CPU_BACKEND="cpu-q8k")
            for name in (
                "GOMAXPROCS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "OMP_NUM_THREADS",
            ):
                env[name] = str(workers)
            for campaign in range(1, args.rounds + 1):
                order = ("cpu", "blas") if campaign % 2 else ("blas", "cpu")
                results = {}
                for engine in order:
                    dest = Path(td) / engine
                    native_env = {**env, "GOAI_QUANT_CPU_ATTENTION": engine}
                    if engine == "blas" and args.blas_threads:
                        native_env["OPENBLAS_NUM_THREADS"] = str(args.blas_threads)
                    subprocess.run(
                        [
                            args.go,
                            args.model,
                            args.tokens,
                            dest,
                            str(args.samples),
                            "attention",
                        ],
                        env=native_env,
                        check=True,
                    )
                    results[engine] = read_trace(dest, args.samples)
                top1 = 0
                for i, cpu_row in enumerate(results["cpu"][0]):
                    a, b = [
                        results[e][1][i].astype(np.float64) for e in ("cpu", "blas")
                    ]
                    if a.shape != b.shape:
                        raise ValueError(
                            "vocabulary shape differs between attention engines"
                        )
                    cos = np.sum(a * b, axis=1) / (
                        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
                    )
                    if not np.isfinite(cos).all() or cos.min() < 0.9995:
                        raise ValueError(
                            f"long-cache logit cosine {cos.min()} at position {cpu_row['position']}"
                        )
                    agree = int(np.sum(np.argmax(a, axis=1) == np.argmax(b, axis=1)))
                    top1 += agree
                    error = float(np.max(np.abs(a - b)))
                    for engine in ("cpu", "blas"):
                        row = results[engine][0][i]
                        writer.writerow(
                            [
                                workers,
                                campaign,
                                engine,
                                row["prefix"],
                                row["position"],
                                row["steps"],
                                row["sample"],
                                row["ns"],
                                cos.min(),
                                agree,
                                error,
                            ]
                        )
                if top1 < 0.97 * len(results["cpu"][0]) * 16:
                    raise ValueError(
                        f"top-token agreement below 97 percent in campaign {campaign}"
                    )
                stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--go", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, nargs="+", required=True)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument(
        "--blas-threads", type=int, help="OpenBLAS threads per call for the native arm"
    )
    args = p.parse_args()
    if args.blas_threads is not None and args.blas_threads < 1:
        p.error("BLAS thread count must be positive")
    if min(*args.workers, args.rounds, args.samples) < 1 or args.samples > 6:
        p.error(
            "workers and rounds must be positive, and samples must be between 1 and 6"
        )
    compare(args)
