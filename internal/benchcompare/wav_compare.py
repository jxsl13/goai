"""Time in-memory WAV reads, downmixing and conversion to 16 kHz."""
import argparse
import csv
from io import BytesIO
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import upfirdn
import soxr
from threadpoolctl import threadpool_limits

from signal_compare import scipy_filter, timed


def mono(data):
    rate, x = wavfile.read(BytesIO(data))
    if x.dtype == np.uint8:
        x = x.astype(np.int16) - 128
        scale = 1/128
    elif x.dtype.kind == "i":
        # SciPy left-aligns 24-bit samples in signed int32.
        scale = 2.0**(1-x.dtype.itemsize*8)
    else:
        scale = 1
    if x.ndim == 2:
        out = x.mean(axis=1, dtype=np.float64)
        out *= scale
        out = out.astype(np.float32)
    else:
        out = x.astype(np.float32)
        out *= np.float32(scale)
    if x.dtype.kind == "f" and not np.isfinite(out).all():
        raise ValueError("nonfinite audio")
    return rate, out


def compare(args, directory):
    env = dict(os.environ, GOAI_WAV_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportDecodeWAV$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    pattern = "^BenchmarkDecodeWAV(Into)?$"
    if args.workers != 1:
        pattern += "/(capture|studio|music)$"
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", f"-test.bench={pattern}", "-test.count=5",
         "-test.benchtime=100ms"], text=True, env=env)
    samples = {}
    regex = r"^BenchmarkDecodeWAV(Into)?/(\w+)(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    for mode, name, ns in re.findall(regex, raw, re.M):
        samples.setdefault((name, mode), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "workers", "go_ns", "reuse_ns", "scipy_ns", "soxr_ns",
                     "max_scipy_error", "max_soxr_error"])
    paths = sorted(directory.glob("*.wav"))
    if not paths or len(samples) != 2*(len(paths) if args.workers == 1 else 3):
        raise ValueError("incomplete exports")
    for path in paths:
        data = path.read_bytes()
        rate, _ = mono(data)
        if args.workers != 1 and rate == 16000:
            continue
        actual = np.fromfile(path.with_suffix(".f32"), "<f4")
        soxr_time = soxr_error = ""
        if rate == 16000:
            result, elapsed = timed(lambda: mono(data)[1])
            np.testing.assert_array_equal(actual, result)
        else:
            fir, up, down, offset = scipy_filter(rate)
            result, elapsed = timed(lambda: upfirdn(
                fir, mono(data)[1], up, down)[offset:offset+16000].astype(np.float32))
            np.testing.assert_allclose(actual, result, rtol=0, atol=1e-7)
            hq, soxr_time = timed(lambda: soxr.resample(mono(data)[1], rate, 16000, quality="HQ"))
            np.testing.assert_equal(hq.shape, actual.shape)
            soxr_error = np.max(np.abs(actual-hq))
        times = [samples[path.stem, mode] for mode in ("", "Into")]
        if any(len(s) != 5 for s in times):
            raise ValueError("incomplete timing samples")
        writer.writerow([path.stem, args.workers, *map(median, times), elapsed, soxr_time,
                         np.max(np.abs(actual-result)), soxr_error])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        compare(args, Path(tmp))
