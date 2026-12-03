"""Interleave TinyLlama CPU decoding on matching tokens and float32 KV caches."""
import argparse
import csv
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def quality(cpp, go):
    a, b = (np.fromfile(directory / "logits.f32", "<f4") for directory in (cpp, go))
    if a.size == 0 or a.size % 32 or a.shape != b.shape:
        raise ValueError(f"incompatible logit arrays {a.shape}, {b.shape}")
    a, b = a.reshape(32, -1), b.reshape(32, -1)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("nonfinite logits")
    cosine = (a*b).sum(1) / np.sqrt((a*a).sum(1) * (b*b).sum(1))
    if not np.isfinite(cosine).all():
        raise ValueError("undefined cosine similarity")
    return float(cosine.min()), int((a.argmax(1) == b.argmax(1)).sum())


def observations(directory, samples):
    with (directory / "samples.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(prefix, j) for prefix in (0, 16) for j in range(1, samples + 1)}
    if len(rows) != len(expected) or {(int(r["prefix"]), int(r["sample"])) for r in rows} != expected:
        raise ValueError("missing or duplicate samples")
    if any(int(r["steps"]) != 16 or int(r["ns"]) <= 0 for r in rows):
        raise ValueError("invalid decode sample")
    return rows


def compare(args):
    with args.model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.sha256").write_text(digest + "\n")
    tokens = args.output / "tokens.txt"
    have_tokens = False
    baseline = "previous-q8k" if args.compare_q8k_builds else "go"
    with tempfile.TemporaryDirectory() as td, (args.output / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["workers", "engine", "campaign", "prefix", "steps", "sample", "ns",
                         "min_cosine", "matching_top1"])
        for workers in args.workers:
            env = dict(os.environ, GOMAXPROCS=str(workers), VECLIB_MAXIMUM_THREADS=str(workers),
                       OPENBLAS_NUM_THREADS=str(workers), OMP_NUM_THREADS=str(workers))
            if args.prompt_file:
                env["GOAI_QUANT_CPU_PROMPT"] = args.prompt_file.read_text()
            for campaign in range(1, args.rounds + 1):
                arms = ["cpp", baseline, "q8k"] if args.q8k else ["cpp", baseline]
                start = (campaign - 1) % len(arms)
                order = arms[start:] + arms[:start]
                if args.q8k and (campaign - 1) // len(arms) % 2:
                    order.reverse()
                dirs = {arm: Path(td) / arm for arm in arms}
                for arm in order:
                    dest = dirs[arm]
                    if arm == "cpp":
                        cmd = [args.cpp, args.libdir, args.model, dest, str(workers), str(args.samples)]
                    else:
                        cmd = [args.q8k if arm == "q8k" else args.go, args.model, tokens, dest, str(args.samples)]
                    log_path = args.output / f"{arm}-{workers}-{campaign}.log"
                    with log_path.open("w") as log:
                        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                                           env={**env, "GOAI_QUANT_CPU_BACKEND": "cpu-q8k" if arm in ("q8k", "previous-q8k") else "cpu"})
                    if arm == "cpp":
                        ids = (dest / "tokens.txt").read_bytes()
                        if have_tokens and tokens.read_bytes() != ids:
                            raise ValueError("token sequence changed between campaigns")
                        if not have_tokens:
                            tokens.write_bytes(ids)
                            have_tokens = True
                if args.compare_q8k_builds:
                    if (dirs[baseline] / "logits.f32").read_bytes() != (dirs["q8k"] / "logits.f32").read_bytes():
                        raise ValueError("the two CPUQ8K builds produced different logits")
                for arm, dest in dirs.items():
                    reference = dirs[baseline] if arm == "cpp" else dest
                    cosine, top1 = quality(dirs["cpp"], reference)
                    for row in observations(dest, args.samples):
                        writer.writerow([workers, arm, campaign, row["prefix"], row["steps"], row["sample"],
                                         row["ns"], cosine, top1])
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "go", "cpp", "libdir", "output"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--prompt-file", type=Path, help="override the default 32-token trace prompt")
    parser.add_argument("--q8k", type=lambda s: Path(s).resolve(), help="GoAI worker built with -tags q8k")
    parser.add_argument("--compare-q8k-builds", action="store_true",
                        help="run --go as the previous CPUQ8K build and require bit-identical logits")
    parser.add_argument("--workers", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if min(*args.workers, args.rounds, args.samples) < 1:
        parser.error("workers, rounds and samples must be positive")
    if args.compare_q8k_builds and not args.q8k:
        parser.error("--compare-q8k-builds requires --q8k")
    compare(args)
