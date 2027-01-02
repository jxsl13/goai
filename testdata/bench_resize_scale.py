"""Measure GoAI and Pillow bicubic resizes on decoded, identical pixels."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

from PIL import Image


def compare(args, directory):
    env = dict(os.environ, GOMAXPROCS=str(args.workers),
               GOAI_SCALE_DIR=str(directory), GOAI_SCALE_INPUTS="1")
    subprocess.run([args.binary, "-test.run=^TestExportResizeScale$"],
                   env=env, stdout=subprocess.DEVNULL, check=True)
    bench = "^BenchmarkResizeWorkspace$/.*/.*/reuse$" if args.reuse else "^BenchmarkResizeScale$"
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench={bench}",
         "-test.benchtime=120ms", f"-test.count={args.rounds}"], env=env, text=True)
    times = {}
    pattern = r"^BenchmarkResizeScale/(\w+)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    if args.reuse:
        pattern = r"^BenchmarkResizeWorkspace/(\w+)/(\w+)/reuse(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, kind, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, kind), []).append(float(ns))

    if not times:
        raise ValueError("missing resize samples")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "input", "width", "height", "go_workers", "go_ns",
                     "pillow_ns", "pillow_rgb_ns"])
    for path in sorted(directory.glob("*.raw")):
        case, kind, w, h = path.stem.split("-")
        samples = times.pop((case, kind))
        if len(samples) != args.rounds:
            raise ValueError(f"missing measurements for {case} {kind}")
        # Pillow receives already converted RGB for YCbCr. GoAI
        # includes conversion from planar 4:2:0 in its resize time.
        mode = {"gray": "L", "ycbcr": "RGB"}.get(kind, "RGBA")
        im = Image.frombytes(mode, (int(w), int(h)), path.read_bytes())
        expected = path.with_suffix(".rgb").read_bytes()
        rgb = im if mode == "RGB" else im.convert("RGB")

        def resize(source):
            if source.mode == "RGBA":
                source = source.convert("RGB")
            out = source.resize((224, 224), Image.Resampling.BICUBIC)
            if out.mode == "L":
                out = out.convert("RGB")
            return out.tobytes()

        def measure(source):
            elapsed = []
            for _ in range(args.rounds + 1):
                start = perf_counter_ns()
                result = resize(source)
                elapsed.append(perf_counter_ns() - start)
                if result != expected:
                    raise ValueError(f"pixel mismatch for {case} {kind} {source.mode}")
            return median(elapsed[1:])

        ns = measure(im)
        # Gray filters once before RGB expansion. RGB conversion can
        # instead be hoisted for decoded RGBA sources.
        rgb_ns = measure(rgb) if mode == "RGBA" else ""
        writer.writerow([case, kind, w, h, args.workers, median(samples), ns, rgb_ns])
    if not raw or times:
        raise ValueError("unexpected benchmark or fixture names")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--reuse", action="store_true", help="time a warmed RGBResizer and output")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if min(args.workers, args.rounds) < 1:
        parser.error("workers and rounds must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        compare(args, Path(tmp))
