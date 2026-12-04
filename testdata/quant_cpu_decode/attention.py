"""Compare CPUQ8K attention providers and optional llama.cpp on long caches."""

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


def agreement(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError("vocabulary shape differs between decoders")
    a, b = reference.astype(np.float64), candidate.astype(np.float64)
    cosine = np.sum(a * b, axis=1) / (
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )
    if not np.isfinite(cosine).all():
        raise ValueError("undefined vocabulary logit cosine")
    matches = int(np.sum(np.argmax(a, axis=1) == np.argmax(b, axis=1)))
    return float(cosine.min()), matches, float(np.max(np.abs(a - b)))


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
        "user_ns",
        "sys_ns",
    ]
    control = "previous" if args.previous_go else args.control_backend
    candidate = "current" if args.previous_go else args.attention_backend
    engines = list(dict.fromkeys((control, candidate)))
    if args.append_only:
        engines.append("append-only")
    if args.cpp:
        engines.append("llamacpp")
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
                i = campaign - 1
                if len(engines) == 4:
                    # Two Williams squares balance positions and adjacent engine pairs.
                    labels = engines if i // 4 % 2 == 0 else [engines[j] for j in (0, 2, 1, 3)]
                    order = [labels[(i + j) % 4] for j in (0, 1, 3, 2)]
                else:
                    offset = i % len(engines)
                    order = engines[offset:] + engines[:offset]
                    if len(engines) == 3 and i // 3 % 2:
                        order.reverse()
                results = {}
                for engine in order:
                    dest = Path(td) / engine
                    if engine == "llamacpp":
                        cmd = [
                            args.cpp,
                            args.libdir,
                            args.model,
                            dest,
                            str(workers),
                            str(args.samples),
                            "attention",
                            args.tokens,
                        ]
                        native_env = dict(env)
                        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
                            native_env[var] = os.pathsep.join(
                                [str(args.libdir), *filter(None, [native_env.get(var)])]
                            )
                        with (args.output / f"llamacpp-{workers}-{campaign}.log").open(
                            "w"
                        ) as log:
                            subprocess.run(
                                cmd,
                                env=native_env,
                                check=True,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                            )
                        if list(
                            map(int, (dest / "tokens.txt").read_text().split())
                        ) != list(map(int, args.tokens.read_text().split())):
                            raise ValueError("llama.cpp used different token IDs")
                    else:
                        route = args.attention_backend if args.previous_go or engine == "append-only" else engine
                        worker = (
                            args.previous_go
                            if args.previous_go and engine == control
                            else args.go
                        )
                        native_env = {**env, "GOAI_QUANT_CPU_ATTENTION": route}
                        native_env["GOAI_QUANT_CPU_APPEND_ONLY"] = "1" if engine == "append-only" else "0"
                        if route == "blas" and args.blas_threads:
                            native_env["OPENBLAS_NUM_THREADS"] = str(args.blas_threads)
                        subprocess.run(
                            [
                                worker,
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
                for i, cpu_row in enumerate(results[control][0]):
                    reference = results[control][1][i]
                    exact = args.previous_go is not None or args.attention_backend == "cpu-q8k"
                    if exact and not np.array_equal(
                        reference.view(np.uint32),
                        results[candidate][1][i].view(np.uint32),
                    ):
                        raise ValueError(
                            f"Go builds or scheduling routes changed logit bytes at position {cpu_row['position']}"
                        )
                    native = agreement(reference, results[candidate][1][i])
                    if native[0] < 0.9995:
                        raise ValueError(
                            f"long-cache logit cosine {native[0]} at position {cpu_row['position']}"
                        )
                    if args.append_only and not np.array_equal(
                        results[candidate][1][i].view(np.uint32),
                        results["append-only"][1][i].view(np.uint32),
                    ):
                        raise ValueError(f"append-only cache changed logits at position {cpu_row['position']}")
                    top1 += native[1]
                    for engine in engines:
                        stats = (
                            agreement(reference, results[engine][1][i])
                            if engine == "llamacpp"
                            else native
                        )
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
                                *stats,
                                row.get("user_ns", ""),
                                row.get("sys_ns", ""),
                            ]
                        )
                if top1 < 0.97 * len(results[control][0]) * 16:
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
    p.add_argument(
        "--previous-go", type=Path, help="compare two builds using the same attention backend"
    )
    p.add_argument("--append-only", action="store_true", help="compare ordinary and privately owned decoding histories")
    p.add_argument("--cpp", type=Path, help="matched llama.cpp CPU worker")
    p.add_argument("--libdir", type=Path, help="llama.cpp shared library directory")
    p.add_argument(
        "--attention-backend",
        choices=["blas", "cpu-q8k"],
        default="blas",
        help="alternative to the ordinary CPU attention control",
    )
    p.add_argument(
        "--control-backend",
        choices=["cpu", "cpu-q8k", "blas"],
        default="cpu",
        help="baseline attention provider",
    )
    args = p.parse_args()
    if not args.previous_go and not args.append_only and args.control_backend == args.attention_backend:
        p.error("control and comparison attention providers must differ")
    if bool(args.cpp) != bool(args.libdir):
        p.error("provide both --cpp and --libdir for a llama.cpp comparison")
    if args.blas_threads is not None and args.blas_threads < 1:
        p.error("BLAS thread count must be positive")
    if min(*args.workers, args.rounds, args.samples) < 1 or args.samples > 6:
        p.error(
            "workers and rounds must be positive, and samples must be between 1 and 6"
        )
    compare(args)
