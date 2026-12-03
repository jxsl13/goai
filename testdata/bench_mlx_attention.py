#!/usr/bin/env python3
"""Compare synchronized float32 grouped-query attention on a single Metal GPU.

Build the Go worker with go test -c -o /tmp/goai-compare.test ./internal/benchcompare.
Run this script with that binary using Python with NumPy and MLX Metal installed.
Use --baseline to rotate both Go revisions through the same campaigns.
The recorded run used NumPy 2.5.5 and MLX 0.32.5.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np


SHAPES = ((1, 512), (32, 0), (128, 0), (32, 128), (32, 512), (32, 1536),
          (64, 512), (128, 1024), (256, 1536))
ARMS = ("goai-default", "goai-flashmm", "mlx-view", "mlx-contiguous", "mlx-view-fused", "mlx-contiguous-fused")


def fixtures(directory, heads=32, kv_heads=4):
    rng = np.random.default_rng(20261203)
    for sq, prefix in SHAPES:
        sk = prefix + sq
        path = directory / f"fixture-{sq:04d}-{prefix:04d}.npz"
        q = rng.uniform(-1, 1, (sq, heads, 64)).astype(np.float32)
        k = rng.uniform(-1, 1, (sk, kv_heads, 64)).astype(np.float32)
        v = rng.uniform(-1, 1, k.shape).astype(np.float32)
        np.savez(path, q=q, k=k, v=v)


def mlx_worker(directory, dest, arm):
    import mlx.core as mx
    from importlib.metadata import version

    mx.set_default_device(mx.gpu)
    for path in sorted(directory.glob("fixture-*.npz")):
        with np.load(path) as arrays:
            inputs = [mx.array(arrays[key])[None].transpose(0, 2, 1, 3) for key in ("q", "k", "v")]
        if "contiguous" in arm:
            inputs = [mx.contiguous(x) for x in inputs]
        mx.eval(*inputs)

        def forward():
            out = mx.fast.scaled_dot_product_attention(
                *inputs, scale=0.125, mask="causal", force_fused=arm.endswith("-fused")
            )
            mx.eval(out)
            return out

        warm = time.perf_counter()
        count = 0
        while count < 3 or time.perf_counter() - warm < 0.2:
            forward()
            count += 1
        samples = []
        for _ in range(9):
            start = time.perf_counter_ns()
            for _ in range(8):
                out = forward()
            samples.append((time.perf_counter_ns() - start) // 8)
        result = np.asarray(out[0].transpose(1, 0, 2))
        np.savez(dest / path.name, out=result)
        meta = {"device": mx.device_info()["device_name"], "version": version("mlx"),
                "samples_ns": samples}
        (dest / path.with_suffix(".json").name).write_text(json.dumps(meta))


def reference_output(path):
    with np.load(path) as arrays:
        q, k, v = (arrays[key].astype(np.float64) for key in ("q", "k", "v"))
    sq, heads, _ = q.shape
    sk, kv_heads, _ = k.shape
    hidden = np.arange(sk)[None, :] > (sk - sq + np.arange(sq)[:, None])
    want = np.empty_like(q)
    for head in range(heads):
        kv = head // (heads // kv_heads)
        scores = (q[:, head] @ k[:, kv].T) * 0.125
        scores[hidden] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        want[:, head] = (weights / weights.sum(axis=1, keepdims=True)) @ v[:, kv]
    return want


def compare(binary, campaigns, csv_path, baseline=None, heads=32, kv_heads=4):
    workers = {name: (binary, name) for name in ARMS if name.startswith("goai-")}
    configs = ARMS
    if baseline:
        for name in ("default", "flashmm"):
            workers["previous-" + name] = (baseline, "goai-" + name)
        configs += ("previous-default", "previous-flashmm")
    if campaigns is None:
        campaigns = len(configs)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fixtures(root, heads, kv_heads)
        paths = sorted(root.glob("fixture-*.npz"))
        oracle = {path.name: reference_output(path) for path in paths}
        raw = []
        medians = {}
        versions = {}
        device = None
        for campaign in range(campaigns):
            campaign_dir = root / str(campaign + 1)
            campaign_dir.mkdir()
            arms = configs[campaign % len(configs):] + configs[:campaign % len(configs)]
            for arm in arms:
                dest = campaign_dir / arm
                dest.mkdir()
                if arm in workers:
                    worker, route = workers[arm]
                    cmd = [worker, "-test.run=^TestMLXAttentionFixture$"]
                    env = {**os.environ, "GOAI_MLX_ATTENTION_DIR": str(root),
                           "GOAI_MLX_ATTENTION_OUT": str(dest), "GOAI_MLX_ATTENTION_ARM": route}
                else:
                    cmd = [sys.executable, __file__, "--worker", str(root), str(dest), arm]
                    env = os.environ
                subprocess.run(cmd, check=True, env=env)
            for path in paths:
                _, sq, prefix = path.stem.split("-")
                want = oracle[path.name]
                with np.load(campaign_dir / "goai-default" / path.name) as arrays:
                    go = arrays["out"].copy()
                for arm in configs:
                    dest = campaign_dir / arm
                    with np.load(dest / path.name) as arrays:
                        actual = arrays["out"]
                    if actual.dtype != np.float32 or actual.shape != want.shape or not np.isfinite(actual).all():
                        raise ValueError(f"{arm} returned invalid float32 output for {path.name}")
                    np.testing.assert_allclose(actual, want, rtol=5e-5, atol=1e-5)
                    np.testing.assert_allclose(actual, go, rtol=5e-5, atol=1e-5)
                    error = float(np.max(np.abs(actual - go)))
                    reference_error = float(np.max(np.abs(actual - want)))
                    meta = json.loads((dest / path.with_suffix(".json").name).read_text())
                    if device is None:
                        device = meta["device"]
                    if meta["device"] != device:
                        raise ValueError(f"{arm} used {meta['device']!r}, expected {device!r}")
                    versions[arm] = meta["version"]
                    samples = meta["samples_ns"]
                    if len(samples) != 9 or min(samples) <= 0:
                        raise ValueError(f"{arm} returned invalid timings for {path.name}")
                    medians.setdefault((int(sq), int(prefix), arm), []).append(statistics.median(samples))
                    for sample, ns in enumerate(samples, 1):
                        raw.append((campaign + 1, arm, int(sq), int(prefix), sample, ns, error, reference_error))
        if csv_path is not None:
            with csv_path.open("w", newline="") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(("campaign", "engine", "queries", "prefix_tokens", "sample",
                                 "ns_per_forward", "max_abs_vs_goai", "max_abs_vs_numpy_f64"))
                writer.writerows(raw)
        print(device, versions, "query heads", heads, "KV heads", kv_heads)
        for sq, prefix in SHAPES:
            print(sq, prefix, {arm: round(statistics.median(medians[sq, prefix, arm]) / 1e3, 2)
                               for arm in configs}, "microseconds")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        mlx_worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("binary", type=Path)
        parser.add_argument("--baseline", type=Path)
        parser.add_argument("--heads", type=int, default=32)
        parser.add_argument("--kv-heads", type=int, default=4)
        parser.add_argument("--campaigns", type=int)
        parser.add_argument("--csv", type=Path)
        args = parser.parse_args()
        if args.campaigns is not None and args.campaigns < 1:
            parser.error("--campaigns must be positive")
        if args.kv_heads < 1 or args.heads < 1 or args.heads % args.kv_heads:
            parser.error("--heads must be a positive multiple of --kv-heads")
        baseline = args.baseline.resolve(strict=True) if args.baseline else None
        compare(args.binary.resolve(strict=True), args.campaigns, args.csv, baseline, args.heads, args.kv_heads)
