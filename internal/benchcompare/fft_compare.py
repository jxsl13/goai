"""Compare GoAI CPU real FFTs with SciPy on identical image batches."""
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
from scipy import fft
from threadpoolctl import threadpool_limits


def arrays(path):
    case, direction, batch, h, w, kind = path.stem.split("-")
    b, h, w = int(batch), int(h), int(w)
    dtype, cdtype = {"f32": ("<f4", "<c8"), "f64": ("<f8", "<c16")}[kind]
    raw = np.fromfile(path, dtype)
    real, packed = (b, h, w), (b, h, w // 2 + 1)
    if direction == "forward":
        x, y = np.split(raw, [b*h*w])
        return case, direction, x.reshape(real), y.view(cdtype).reshape(packed)
    x, y = np.split(raw, [2*b*h*packed[-1]])
    return case, direction, x.view(cdtype).reshape(packed), y.reshape(real)


def compare(args, directory):
    names = ["Image"]
    if args.include_prime:
        names.append("Prime")
    if args.include_frame:
        names.append("Frame")
    suite = "FFTOutputs" if args.outputs else "(?:" + "|".join(names) + ")FFT"
    for binary, folder in ((args.binary, directory), (args.base, directory / "base")):
        if not binary:
            continue
        folder.mkdir(exist_ok=True)
        env = dict(os.environ, GOAI_FFT_DIR=str(folder), GOMAXPROCS=str(args.workers))
        subprocess.run([binary, f"-test.run=^TestExport{suite}$"], check=True,
                       env=env, stdout=subprocess.DEVNULL)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$",
         "-test.benchtime=100ms", f"-test.count={args.rounds}"], text=True, env=env)
    times = {}
    pattern = rf"^Benchmark{suite}/(\w+)/(\w+)(?:/(execute|into))?(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for case, direction, mode, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, direction, mode), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    extra = ["base_relative_l2", "base_bitwise_equal"] if args.base else []
    if args.outputs:
        extra += ["go_execute_ns", "numpy_out_ns", "numpy_relative_l2"]
    go_field = "go_into_ns" if args.outputs else "go_ns"
    writer.writerow(["case", "direction", "workers", go_field, "scipy_ns",
                     "max_error", "relative_l2", *extra])
    if not times:
        raise ValueError("no benchmark timings")
    for path in sorted(directory.glob("*.bin")):
        case, direction, x, got = arrays(path)
        samples = times.pop((case, direction, "into" if args.outputs else ""))
        if len(samples) != args.rounds:
            raise ValueError(f"missing samples for {case} {direction}")

        def run():
            if direction == "forward":
                return fft.rfft2(x, workers=args.workers)
            return fft.irfft2(x, s=got.shape[-2:], workers=args.workers)

        expected = run()
        np.testing.assert_equal(got.shape, expected.shape)
        np.testing.assert_equal(got.dtype, expected.dtype)
        if not (np.isfinite(got).all() and np.isfinite(expected).all()):
            raise ValueError("nonfinite spectrum or output")
        delta = np.abs(got - expected).astype(np.float64)
        magnitude = np.abs(expected).astype(np.float64)
        relative = np.linalg.norm(delta) / np.linalg.norm(magnitude)
        tol = 1e-5 if x.real.dtype == np.float32 else 1e-12
        if relative > tol or delta.max() > tol * magnitude.max():
            raise ValueError(f"{case} {direction} relative error {relative}, max {delta.max()}")
        baseline = []
        if args.base:
            _, _, old_x, old = arrays(directory / "base" / path.name)
            np.testing.assert_array_equal(x, old_x)
            old_delta = np.abs(got - old).astype(np.float64)
            old_relative = np.linalg.norm(old_delta) / np.linalg.norm(np.abs(old).astype(np.float64))
            if not (old_relative <= tol and old_delta.max() <= tol * np.abs(old).max()):
                raise ValueError(f"{case} {direction} baseline error {old_relative}")
            baseline = [old_relative, old.tobytes() == got.tobytes()]
        elapsed = []
        for _ in range(args.rounds):
            start = perf_counter_ns()
            result = run()
            elapsed.append(perf_counter_ns() - start)
            del result
        if args.outputs:
            execute = times.pop((case, direction, "execute"))
            if len(execute) != args.rounds:
                raise ValueError(f"missing allocated timings for {case} {direction}")
            out = np.empty_like(got)

            def reuse():
                if direction == "forward":
                    return np.fft.rfft2(x, out=out)
                return np.fft.irfft2(x, s=got.shape[-2:], out=out)

            if reuse() is not out:
                raise ValueError("NumPy did not reuse the destination")
            error = np.abs(got - out).astype(np.float64)
            rel = np.linalg.norm(error) / np.linalg.norm(np.abs(out).astype(np.float64))
            if not (rel <= tol and error.max() <= tol * np.abs(out).max()):
                raise ValueError(f"{case} {direction} NumPy error {rel}")
            reused = []
            for _ in range(args.rounds):
                start = perf_counter_ns()
                reuse()
                reused.append(perf_counter_ns() - start)
            baseline.extend([median(execute), median(reused), rel])
        writer.writerow([case, direction, args.workers, median(samples), median(elapsed),
                         delta.max(), relative, *baseline])
    if times:
        raise ValueError(f"missing fixtures {list(times)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--include-prime", action="store_true", help="also measure prime and fallback cases")
    parser.add_argument("--include-frame", action="store_true", help="also measure float32 image frames")
    parser.add_argument("--outputs", action="store_true", help="measure reusable outputs with ops test binaries")
    parser.add_argument("--base", help="check results against this baseline test binary too")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.outputs and (args.include_prime or args.include_frame):
        parser.error("--outputs uses its own fixture set")
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
