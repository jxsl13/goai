"""Compare GoAI, NumPy and PyTorch CPU grouped-query attention on shared tensors."""

import argparse
import csv
import hashlib
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def shapes(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def inputs(case):
    import numpy as np

    q, k, h, kv, d, window = (
        int(case[key])
        for key in ("queries", "keys", "heads", "kv_heads", "dim", "window")
    )

    def matrix(rows, cols, seed):
        v = (np.arange(rows * cols, dtype=np.uint32) + np.uint32(seed)) * np.uint32(
            2654435761
        )
        v = (v ^ (v >> 16)) * np.uint32(2246822519)
        return (
            (((v >> 17) & 255).astype(np.int32) - 127).astype(np.float32) / 128
        ).reshape(rows, cols)

    query = matrix(q, h * d, 13).reshape(q, kv, h // kv, d).transpose(1, 2, 0, 3)
    key = matrix(k, kv * d, 14).reshape(k, kv, d).transpose(1, 0, 2)
    value = matrix(k, kv * d, 15).reshape(k, kv, d).transpose(1, 0, 2)
    if window:
        if q != 1:
            raise ValueError("the window fixture requires one query")
        key, value = key[:, -window:], value[:, -window:]
    return query, key, value


def numpy_op(query, key, value, causal=False):
    import numpy as np

    kt = key.transpose(0, 2, 1)[:, None]
    values = value[:, None]
    scale = 1 / math.sqrt(query.shape[-1])

    queries, keys = query.shape[-2], key.shape[-2]
    masked = np.arange(keys)[None, :] > (keys - queries) + np.arange(queries)[:, None] if causal else None

    def run():
        scores = np.matmul(query, kt) * scale
        if masked is not None:
            np.copyto(scores, -np.inf, where=masked)
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        return np.matmul(scores, values)

    return run


def torch_op(q, k, v, causal=False, packed=False):
    import torch

    kv, rep, rows, d = q.shape
    query = torch.from_numpy(q.reshape(1, kv * rep, rows, d))
    key, value = torch.from_numpy(k[None]), torch.from_numpy(v[None])

    if packed:
        query, key, value = (t.contiguous() for t in (query, key, value))
    keys = key.shape[-2]
    mask = None
    if causal and rows != keys:
        mask = torch.arange(keys)[None, :] <= keys - rows + torch.arange(rows)[:, None]

    def run():
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=causal and mask is None, enable_gqa=rep != 1
        )

    return run


def python_worker(args):

    if args.worker in ("pytorch", "pytorch-packed"):
        import torch

        torch.set_num_threads(args.workers)
        torch.set_num_interop_threads(1)
    with (args.output / "python.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for case in shapes(args.shapes):
            q, k, v = inputs(case)
            causal = bool(int(case.get("causal", 0)))
            if args.worker in ("pytorch", "pytorch-packed"):
                run = torch_op(q, k, v, causal, packed=args.worker == "pytorch-packed")
            else:
                run = numpy_op(q, k, v, causal)
            start = time.perf_counter()
            count = 0
            while count < 2 or time.perf_counter() - start < 0.03:
                run()
                count += 1
            batch = max(1, int(0.008 * count / (time.perf_counter() - start)))
            for sample in range(1, 4):
                t = time.perf_counter_ns()
                for _ in range(batch):
                    result = run()
                writer.writerow(
                    [
                        case["case"],
                        sample,
                        (time.perf_counter_ns() - t) // batch,
                        "",
                        "",
                    ]
                )
            if args.worker in ("pytorch", "pytorch-packed"):
                result = result.numpy().reshape(q.shape)
            result.transpose(2, 0, 1, 3).astype("<f4").tofile(
                args.output / (case["case"] + ".f32")
            )


def go_timings(binary, workers, env, dest):
    cmd = [
        binary,
        "-test.run=^$",
        "-test.bench=^BenchmarkGroupedQueryDecode$",
        "-test.benchmem",
        "-test.benchtime=50ms",
        "-test.count=3",
        "-test.cpu=" + str(workers),
    ]
    out = subprocess.check_output(
        cmd, text=True, env={**env, "GOAI_GROUPED_DECODE_OUTPUT": str(dest)}
    )
    obs = []
    counts = {}
    for line in out.splitlines():
        fields = line.split()
        if (
            not fields
            or not fields[0].startswith("BenchmarkGroupedQueryDecode/")
            or "ns/op" not in fields
        ):
            continue
        name = (
            re.sub(r"-\d+$", "", fields[0].split("/")[1])
            if workers > 1
            else fields[0].split("/")[1]
        )
        counts[name] = counts.get(name, 0) + 1
        obs.append(
            [
                name,
                counts[name],
                fields[fields.index("ns/op") - 1],
                fields[fields.index("B/op") - 1],
                fields[fields.index("allocs/op") - 1],
            ]
        )
    return obs


def compare(args):
    import numpy as np

    cases = shapes(args.shapes)
    ref = {
        case["case"]: numpy_op(*(a.astype(np.float64) for a in inputs(case)), causal=bool(int(case.get("causal", 0))))()
        .transpose(2, 0, 1, 3)
        .ravel()
        for case in cases
    }
    env = dict(os.environ, GOAI_GROUPED_DECODE_SHAPES=str(args.shapes.resolve()))
    for name in (
        "GOMAXPROCS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        env[name] = str(args.workers)
    go = {}
    if args.previous:
        go["previous"] = args.previous
    go["current"] = args.current
    if args.blas:
        go["blas"] = args.blas
    arms = [*go, "numpy", "pytorch"]
    if args.packed_reference:
        arms.append("pytorch-packed")
    expected = {(c["case"], i) for c in cases for i in range(1, 4)}
    hashes = {}
    with (
        tempfile.TemporaryDirectory() as td,
        args.output.open("w", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "campaign",
                "workers",
                "engine",
                "case",
                "sample",
                "ns",
                "go_bytes",
                "go_allocs",
                "sha256",
                "max_abs_error",
            ]
        )
        for campaign in range(args.rounds):
            j = campaign % len(arms)
            order = arms[j:] + arms[:j]
            if campaign // len(arms) % 2:
                order.reverse()
            for arm in order:
                dest = Path(td) / f"{campaign}-{arm}"
                dest.mkdir()
                if arm in go:
                    provider = "blas" if arm == "blas" else "cpu"
                    native_env = {**env, "GOAI_GROUPED_DECODE_BACKEND": provider}
                    if arm == "blas" and args.blas_threads:
                        native_env["OPENBLAS_NUM_THREADS"] = str(args.blas_threads)
                    obs = go_timings(go[arm], args.workers, native_env, dest)
                else:
                    subprocess.run(
                        [
                            sys.executable,
                            __file__,
                            "--worker",
                            arm,
                            "--workers",
                            str(args.workers),
                            "--shapes",
                            args.shapes,
                            "--output",
                            dest,
                        ],
                        check=True,
                        env=env,
                    )
                    with (dest / "python.csv").open() as f:
                        obs = list(csv.reader(f))
                if (
                    len(obs) != len(expected)
                    or {(r[0], int(r[1])) for r in obs} != expected
                ):
                    raise ValueError(
                        f"{arm} emitted incomplete timing observations: {len(obs)}"
                    )
                numeric = {}
                for name, want in ref.items():
                    data = (dest / (name + ".f32")).read_bytes()
                    got = np.frombuffer(data, "<f4")
                    if got.shape != want.shape or not np.isfinite(got).all():
                        raise ValueError(f"invalid {arm} output for {name}")
                    diff = float(np.max(np.abs(got - want)))
                    if diff > 2e-5:
                        raise ValueError(f"{arm} {name} max absolute error {diff}")
                    digest = hashlib.sha256(data).hexdigest()
                    if (
                        arm in ("previous", "current")
                        and hashes.setdefault(name, digest) != digest
                    ):
                        raise ValueError(f"GoAI output changed for {name}")
                    numeric[name] = digest, diff
                for name, sample, ns, memory, allocs in obs:
                    writer.writerow(
                        [
                            campaign + 1,
                            args.workers,
                            arm,
                            name,
                            sample,
                            ns,
                            memory,
                            allocs,
                            *numeric[name],
                        ]
                    )
                stream.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=lambda v: Path(v).resolve())
    p.add_argument(
        "--blas",
        type=lambda v: Path(v).resolve(),
        help="Go test binary with the native BLAS provider",
    )
    p.add_argument(
        "--blas-threads", type=int, help="OpenBLAS threads per call for the native arm"
    )
    p.add_argument("--current", type=lambda v: Path(v).resolve())
    p.add_argument("--worker", choices=["numpy", "pytorch", "pytorch-packed"])
    p.add_argument("--packed-reference", action="store_true", help="also time PyTorch with prepacked head-major inputs")
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--shapes",
        type=Path,
        default=Path(__file__).with_name("cpu_grouped_decode_shapes.csv"),
    )
    args = p.parse_args()
    if args.blas_threads is not None and args.blas_threads < 1:
        p.error("BLAS thread count must be positive")
    if args.worker:
        python_worker(args)
    elif (
        args.current
        and (args.previous or args.blas)
        and args.workers > 0
        and args.rounds > 0
    ):
        compare(args)
    else:
        p.error(
            "provide a current Go binary, a previous or BLAS binary and positive worker and round counts"
        )
