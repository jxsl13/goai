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


def ycbcr_planes(raw):
    # Broadcast each chroma sample across its 2x2 group. Preserve
    # Go's luma-dependent rounding before clipping to eight bits.
    n = 720 * 1280
    y, cb, cr = np.split(np.frombuffer(raw, np.uint8).astype(np.int32), [n, n + n//4])
    yy = y.reshape(360, 2, 640, 2) * 65793
    u = cb.reshape(360, 1, 640, 1) - 128
    v = cr.reshape(360, 1, 640, 1) - 128
    for offset in (91881*v, -22554*u - 46802*v, 116130*u):
        yield ((yy + offset) >> 16).clip(0, 255).reshape(720, 1280)


def cpp_tensor(binary, raw, expected, rounds):
    result = subprocess.check_output([binary, str(rounds)], input=raw)
    elapsed = np.frombuffer(result, np.float64, count=rounds)
    actual = np.frombuffer(result, np.float32, offset=8*rounds).reshape(expected.shape)
    np.testing.assert_array_equal(actual, expected)
    return median(elapsed)


def repeat_native(args, directory):
    raw = (directory / "ycbcr.raw").read_bytes()
    expected = np.fromfile(directory / "ycbcr.f32", "<f4")

    def run_go():
        output = subprocess.check_output([
            args.binary, "-test.run=^$", "-test.bench=^BenchmarkVisionInto$/ycbcr/1280/reuse",
            "-test.benchtime=300ms"], env=dict(os.environ, GOMAXPROCS="1"), text=True)
        return float(re.search(r"([\d.]+) ns/op", output)[1])

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["round", "go_ns", "cpp_ns"])
    for i in range(args.rounds):
        if i % 2:
            go = run_go()
        cpp = cpp_tensor(args.native, raw, expected, 51)
        if i % 2 == 0:
            go = run_go()
        writer.writerow([i, go, cpp])


def compare(args, directory):
    env = dict(os.environ, GOAI_VISION_COMPARE_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportVisionPreprocess$"], check=True,
                   env=env, stdout=subprocess.DEVNULL)
    if args.repeat_native:
        return repeat_native(args, directory)
    output = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkVision(Preprocess|Into)$/.*/1280",
        "-test.benchtime=120ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = r"^BenchmarkVision(?:Preprocess|Into)/(\w+)/1280x720/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for kind, op, ns in re.findall(pattern, output, re.M):
        times.setdefault((kind, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["input", "operation", "workers", "go_ns", "reference", "reference_ns"])
    # Match the high byte of Go's 16-bit premultiplied samples.
    values = np.arange(256, dtype=np.uint32)
    lookup = ((values[:, None] * values * 257 // 255) >> 8).astype(np.float32) / 255
    kinds = ["rgba", "gray", "nrgba"]
    if (directory / "ycbcr.raw").exists():
        kinds.append("ycbcr")
    for kind in kinds:
        raw = (directory / (kind + ".raw")).read_bytes()
        if kind != "ycbcr":
            img = Image.frombytes("L" if kind == "gray" else "RGBA", (1280, 720), raw)
            pixels = np.frombuffer(raw, np.uint8).reshape(720, 1280, -1)

        def tensor(result=None):
            if result is None:
                result = np.empty((3, 720, 1280), np.float32)
            if kind == "ycbcr":
                for i, plane in enumerate(ycbcr_planes(raw)):
                    np.divide(plane, 255, out=result[i], dtype=np.float32)
            elif kind == "gray":
                np.divide(pixels[:, :, 0], 255, out=result[0], dtype=np.float32)
                result[1:] = result[0]
            elif kind == "rgba":
                np.divide(pixels[:, :, :3].transpose(2, 0, 1), 255, out=result, dtype=np.float32)
            else:
                for i in range(3):
                    result[i] = lookup[pixels[:, :, 3], pixels[:, :, i]]
            return result

        def resize():
            if kind == "ycbcr":
                packed = np.stack(list(ycbcr_planes(raw)), axis=-1).astype(np.uint8)
                return Image.fromarray(packed).resize((224, 224), Image.Resampling.BICUBIC).tobytes()
            if kind == "gray":
                return img.resize((224, 224), Image.Resampling.BICUBIC).convert("RGB").tobytes()
            return img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC).tobytes()

        planes = np.fromfile(directory / (kind + ".f32"), "<f4").reshape(3, 720, 1280)
        rgb = (directory / (kind + ".rgb")).read_bytes()
        resize_ref = "NumPy+Pillow" if kind == "ycbcr" else "Pillow"
        checks = [("tensor", tensor, planes, "NumPy"), ("resize", resize, rgb, resize_ref)]
        if (kind, "reuse") in times:
            dst = np.empty_like(planes)
            checks.append(("reuse", lambda: tensor(dst), planes, "NumPy"))
            if kind == "ycbcr" and args.native:
                ns = cpp_tensor(args.native, raw, planes, max(51, args.rounds))
                writer.writerow([kind, "reuse", args.workers, median(times[kind, "reuse"]), "C++", ns])
        for op, run, expected, ref in checks:
            samples = times[kind, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing benchmark results for {kind} {op}")
            writer.writerow([kind, op, args.workers, median(samples), ref,
                             measure(run, expected, args.rounds)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--native", help="compiled bench_vision_ycbcr.cpp")
    parser.add_argument("--repeat-native", action="store_true",
                        help="alternate single-worker Go and C++ YCbCr conversion")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.repeat_native and (not args.native or args.workers != 1):
        parser.error("--repeat-native requires --native and one worker")
    with tempfile.TemporaryDirectory() as tmp:
        compare(args, Path(tmp))
