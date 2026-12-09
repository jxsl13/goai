"""Verify the frozen GGUF shards, run either reader comparison, or summarize a CSV."""
import argparse
import csv
import hashlib
from decimal import Decimal
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_text())
FIELDS = ("block", "slot", "arm", "open_ns", "consume_ns", "wall_ns")


def shard_paths(directory):
    paths = [directory / item["file"] for item in MANIFEST["model"]["shards"]]
    for path, item in zip(paths, MANIFEST["model"]["shards"]):
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"{path.name}: size differs from the original shard")
    return paths


def verify_files(directory):
    for path, item in zip(shard_paths(directory), MANIFEST["model"]["shards"]):
        with path.open("rb") as reader:
            digest = hashlib.file_digest(reader, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{path.name}: SHA-256 mismatch")
        print(path.name, digest)

    from oracle import inspect
    fields, parts = inspect(shard_paths(directory))
    expected = MANIFEST["oracle"]
    for key in ("metadata_sha256", "tokenizer_sha256", "tensors_sha256", "keys", "tensors", "weight_bytes"):
        if fields[key] != expected[key]:
            raise ValueError(f"independent header parser: mismatch in {key}")
    endpoints = b"".join(bytes.fromhex(fields[k]) for k in expected["endpoint_order"])
    if hashlib.sha256(endpoints).hexdigest() != expected["endpoint_concat_sha256"]:
        raise ValueError("independent header parser: tensor endpoint mismatch")
    for item, observed in zip(MANIFEST["model"]["shards"], parts):
        for key in ("keys", "tensors", "header_bytes", "data_offset"):
            if item[key] != observed[key]:
                raise ValueError(f"{item['file']}: mismatch in {key}")


def median_ms(times_ns):
    ordered = sorted(int(value) for value in times_ns)
    middle = len(ordered) // 2
    return Decimal(ordered[(len(ordered) - 1) // 2] + ordered[middle]) / Decimal(2_000_000)


def summarize(path):
    with path.open(newline="") as stream:
        measured = [row for row in csv.DictReader(stream) if int(row["block"]) >= 0]
    for name in sorted({row["arm"] for row in measured}):
        rows = [r for r in measured if r["arm"] == name]
        open_ns = [int(r["open_ns"]) for r in rows]
        consume_ns = [int(r["consume_ns"]) for r in rows]
        through_ns = [a + b for a, b in zip(open_ns, consume_ns)]
        wall_ns = [int(r["wall_ns"]) for r in rows]
        med = [median_ms(values) for values in (open_ns, consume_ns, through_ns, wall_ns)]
        print(name, f"n={len(rows)}", *(f"{value:.3f}" for value in med))


def run(args):
    paths = shard_paths(args.models.resolve())
    shards = MANIFEST["model"]["shards"]
    oracle = MANIFEST["oracle"]
    keys = ("metadata_sha256", "tokenizer_sha256", "tensors_sha256", "keys",
            "tensors", "weight_bytes", "architecture", "blocks", "tokens", "merges", "token_types")
    env = dict(os.environ, GOMAXPROCS="12", VECLIB_MAXIMUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
    for key in ("DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES"):
        env.pop(key, None)
    arms = {"go": [args.go_reader.resolve()]}
    if args.series == "native":
        if args.cpp_reader is None:
            raise ValueError("--cpp-reader is required for the native series")
        cpp = args.cpp_reader.resolve()
        arms.update(cpp_header=[cpp, "header"], cpp_mapped=[cpp, "mapped"])
        schedule = [(-1, i, name) for i, name in enumerate(arms)]
        for block, order in enumerate(list(itertools.permutations(arms)) * 2):
            schedule.extend((block, i, name) for i, name in enumerate(order))
    else:
        arms["python"] = [args.python, HERE / "reader.py"]
        # Retain the original within-block ordering of these two readers.
        with (HERE / "go-python.csv").open(newline="") as stream:
            schedule = [(int(r["block"]), int(r["slot"]), r["arm"]) for r in csv.DictReader(stream)]
    first_samples = None
    with args.out.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for block, slot, name in schedule:
            for path, item in zip(paths, shards):
                with path.open("rb") as f:
                    if len(f.read(item["data_offset"])) != item["data_offset"]:
                        raise ValueError(f"short header: {path.name}")
            start = time.perf_counter_ns()
            result = subprocess.run([*arms[name], *paths], capture_output=True, check=True,
                                    text=True, env=env)
            wall_ns = time.perf_counter_ns() - start
            fields = dict(line.split(" ", 1) for line in result.stdout.splitlines())
            for key in keys:
                if fields.get(key) != str(oracle[key]):
                    raise ValueError(f"{name}: mismatch in {key}")
            samples = {k: v for k, v in fields.items() if k.endswith("_hex") or k == "mid_token_type"}
            if first_samples is None:
                first_samples = samples
            if samples != first_samples:
                raise ValueError(f"{name}: tokenizer accessors disagree")
            if name != "cpp_header":
                endpoints = b"".join(bytes.fromhex(fields[k]) for k in oracle["endpoint_order"])
                if hashlib.sha256(endpoints).hexdigest() != oracle["endpoint_concat_sha256"]:
                    raise ValueError(f"{name}: mapped tensor views disagree")
            writer.writerow(dict(block=block, slot=slot, arm=name, open_ns=fields["open_ns"],
                                 consume_ns=fields["consume_ns"], wall_ns=wall_ns))
            out.flush()
    summarize(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("models", type=Path)
    summary = commands.add_parser("summary")
    summary.add_argument("csv", type=Path)
    bench = commands.add_parser("run")
    bench.add_argument("series", choices=("native", "go-python"))
    bench.add_argument("--models", required=True, type=Path)
    bench.add_argument("--go-reader", required=True, type=Path)
    bench.add_argument("--cpp-reader", type=Path)
    bench.add_argument("--python", default=sys.executable)
    bench.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        verify_files(args.models)
    elif args.command == "summary":
        summarize(args.csv)
    else:
        run(args)
