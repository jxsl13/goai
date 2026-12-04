"""Measure independent GoAI CPUQ8K decoders sharing one set of model weights."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def compare(args):
    env = dict(os.environ, GOMAXPROCS=str(args.workers), GOAI_QUANT_CPU_BACKEND="cpu-q8k",
               OMP_NUM_THREADS=str(args.workers), VECLIB_MAXIMUM_THREADS=str(args.workers))
    prefixes = (0, 16) if args.prefix is None else (args.prefix,)
    if args.prefix is not None:
        env["GOAI_QUANT_CPU_BENCH_PREFIX"] = str(args.prefix)
    else:
        env.pop("GOAI_QUANT_CPU_BENCH_PREFIX", None)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td, (args.output/"samples.csv").open("w", newline="") as times, \
            (args.output/"idle.csv").open("w", newline="") as idle:
        dest = Path(td)
        timings, pauses = csv.writer(times), csv.writer(idle)
        timings.writerow(["workers", "streams", "engine", "campaign", "prefix", "steps", "sample", "ns",
                          "user_ns", "sys_ns", "trace_sha256"])
        pauses.writerow(["workers", "streams", "engine", "campaign", "window", "wall_ns", "user_ns", "sys_ns"])
        for streams in args.streams:
            digest = None
            expected = {(p, i) for p in prefixes for i in range(1, args.samples+1)}
            for campaign in range(1, args.rounds+1):
                order = [("previous", args.previous), ("current", args.current)]
                if campaign % 2 == 0:
                    order.reverse()
                for engine, binary in order:
                    subprocess.run([binary, args.model, args.tokens, dest, str(args.samples), str(streams)],
                                   env={**env, "GOAI_QUANT_CPU_APPEND_ONLY": "1" if args.append_only and engine == "current" else "0"}, check=True)
                    with (dest/"logits.f32").open("rb") as f:
                        trace = hashlib.file_digest(f, "sha256").hexdigest()
                    size = (dest/"logits.f32").stat().st_size
                    if size == 0 or size % (streams*32*4) or (digest is not None and digest != trace):
                        raise ValueError(f"{engine} returned inconsistent concurrent logits")
                    digest = trace
                    with (dest/"samples.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    if len(rows) != len(expected) or {(int(z["prefix"]),int(z["sample"])) for z in rows} != expected:
                        raise ValueError("incomplete concurrent observations")
                    for z in rows:
                        if int(z["streams"]) != streams or int(z["steps"]) != 16 or int(z["ns"]) <= 0:
                            raise ValueError("invalid concurrent sample")
                        timings.writerow([args.workers, streams, engine, campaign, z["prefix"], z["steps"],
                                          z["sample"], z["ns"], z["user_ns"], z["sys_ns"], trace])
                    with (dest/"idle.csv").open() as f:
                        windows = list(csv.DictReader(f))
                    if [int(z["window"]) for z in windows] != [1, 2]:
                        raise ValueError("incomplete idle observations")
                    for z in windows:
                        pauses.writerow([args.workers, streams, engine, campaign, z["window"],
                                         z["wall_ns"], z["user_ns"], z["sys_ns"]])
                    times.flush()
                    idle.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokens", "previous", "current", "output"):
        parser.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    parser.add_argument("--append-only", action="store_true", help="use privately owned caches in the current worker")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--streams", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--prefix", type=int, help="override both default prefixes with a single cache length")
    args = parser.parse_args()
    if args.prefix is not None and args.prefix < 0:
        parser.error("prefix must be nonnegative")
    if min(*args.streams, args.workers, args.rounds, args.samples) < 1:
        parser.error("workers, streams, rounds and samples must be positive")
    compare(args)
