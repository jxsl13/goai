"""Compare Go vision preprocessing with Pillow and NumPy on identical rows."""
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

import numpy as np
from PIL import Image


def measure(run, expected, rounds):
    np.testing.assert_array_equal(run(), expected)
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        value = run()
        samples.append(perf_counter_ns() - start)
        np.testing.assert_array_equal(value, expected)
    return median(samples)


def compare(args, directory):
    env = dict(os.environ, GOAI_VISION_COMPARE_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportVisionPreprocess$"], check=True,
                   env=env, stdout=subprocess.DEVNULL)
    output = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkVisionPreprocess$/.*/1280",
        "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkVisionPreprocess/(\w+)/1280x720/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for kind, op, ns in re.findall(pattern, output, re.M):
        times.setdefault((kind, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["input", "operation", "workers", "go_ns", "reference", "reference_ns"])
    # Match the high byte of Go's 16-bit premultiplied samples.
    values = np.arange(256, dtype=np.uint32)
    lookup = ((values[:, None] * values * 257 // 255) >> 8).astype(np.float32) / 255
    for kind in ("rgba", "gray", "nrgba"):
        raw = (directory / (kind + ".raw")).read_bytes()
        img = Image.frombytes("L" if kind == "gray" else "RGBA", (1280, 720), raw)
        pixels = np.frombuffer(raw, np.uint8).reshape(720, 1280, -1)

        def tensor():
            result = np.empty((3, 720, 1280), np.float32)
            if kind == "gray":
                np.divide(pixels[:, :, 0], 255, out=result[0], dtype=np.float32)
                result[1:] = result[0]
            elif kind == "rgba":
                np.divide(pixels[:, :, :3].transpose(2, 0, 1), 255, out=result, dtype=np.float32)
            else:
                for i in range(3):
                    result[i] = lookup[pixels[:, :, 3], pixels[:, :, i]]
            return result

        def resize():
            if kind == "gray":
                return img.resize((224, 224), Image.Resampling.BICUBIC).convert("RGB").tobytes()
            return img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC).tobytes()

        planes = np.fromfile(directory / (kind + ".f32"), "<f4").reshape(3, 720, 1280)
        rgb = (directory / (kind + ".rgb")).read_bytes()
        for op, run, expected, ref in [("tensor", tensor, planes, "NumPy"),
                                        ("resize", resize, rgb, "Pillow")]:
            samples = times[kind, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing benchmark results for {kind} {op}")
            writer.writerow([kind, op, args.workers, median(samples), ref,
                             measure(run, expected, args.rounds)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(args, Path(tmp))
