"""Measure dense and padded clips against equivalent FIR and soxr controls."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np
from scipy.signal import upfirdn
import soxr
from threadpoolctl import threadpool_limits

from signal_compare import scipy_filter, timed


def rounded_reference(rate, count, x):
    """Prepare a NumPy polyphase control outside the timed interval."""
    phases = 1024
    cutoff = 0.94 * min(1.0, 16000 / rate)
    radius = math.ceil(32 / cutoff)
    taps = np.arange(2*radius) + 1 - radius
    offsets = taps[None, :] - np.arange(phases)[:, None] / phases
    angle = np.pi * offsets / radius
    weights = (0.42 + 0.5*np.cos(angle) + 0.08*np.cos(2*angle)) * np.sinc(cutoff*offsets)
    weights /= weights.sum(axis=1, keepdims=True)

    def convert():
        padded = np.pad(x, radius+1)
        windows = np.lib.stride_tricks.sliding_window_view(padded, 2*radius)
        out = np.empty(count, dtype=np.float32)
        for start in range(0, count, 512):
            stop = min(start+512, count)
            pos = np.arange(start, stop, dtype=np.int64)*rate
            phase = ((pos % 16000)*phases + 8000) // 16000
            index = pos // 16000 + 2 + phase // phases
            out[start:stop] = np.einsum("ij,ij->i", windows[index], weights[phase % phases])
        return out

    return convert


def compare(args, directory):
    env = dict(os.environ, GOAI_RESAMPLE_SPANS=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportResampleSpans$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkResample(Spans|Into)$",
         "-test.benchtime=100ms", "-test.count=5"], text=True, env=env)
    samples = {}
    pattern = r"^BenchmarkResample(Spans|Into)/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for mode, name, ns in re.findall(pattern, raw, re.M):
        samples.setdefault((name, mode), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "rate", "n", "go_ns", "reuse_ns",
                     "scipy_ns", "soxr_ns", "max_scipy_error", "max_soxr_error",
                     "rounded_numpy_ns", "max_rounded_error"])
    paths = sorted(directory.glob("*.bin"))
    if not paths or len(samples) != 2*len(paths):
        raise ValueError("incomplete exports")
    for path in paths:
        with path.open("rb") as f:
            rate, n = map(int, np.fromfile(f, "<i8", 2))
            x = np.fromfile(f, "<f4", n)
            actual = np.fromfile(f, "<f4")
        count = (n*16000 + rate//2)//rate
        if actual.size != count or not np.isfinite(actual).all():
            raise ValueError("invalid output")
        elapsed = error = ""
        rounded_ns = rounded_error = ""
        if 16000 // math.gcd(rate, 16000) <= 1024:
            fir, up, down, offset = scipy_filter(rate)
            result, elapsed = timed(lambda: upfirdn(
                fir, x, up, down)[offset:offset+count].astype(np.float32))
            np.testing.assert_allclose(actual, result, rtol=0, atol=1e-7)
            error = np.max(np.abs(actual-result))
        elif count >= 1024:
            rounded, rounded_ns = timed(rounded_reference(rate, count, x))
            np.testing.assert_allclose(actual, rounded, rtol=0, atol=1e-7)
            rounded_error = np.max(np.abs(actual-rounded))
        hq, soxr_ns = timed(lambda: soxr.resample(x, rate, 16000, quality="HQ"))
        if hq.shape != actual.shape or not np.isfinite(hq).all():
            raise ValueError("invalid soxr result")
        times = [samples[path.stem, mode] for mode in ("Spans", "Into")]
        if any(len(s) != 5 for s in times):
            raise ValueError("missing samples")
        writer.writerow([path.stem, args.workers, rate, n, *map(median, times),
                         elapsed, soxr_ns, error, np.max(np.abs(actual-hq)),
                         rounded_ns, rounded_error])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
