"""Time speech preprocessing on shared synthetic float32 inputs."""

import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import scipy
from scipy.signal import upfirdn
import soxr


def timed(run):
    times = []
    for rep in range(16):
        start = time.perf_counter_ns()
        result = run()
        elapsed = time.perf_counter_ns() - start
        if rep:
            times.append(elapsed)
        if rep != 15:
            del result
    return result, statistics.median(times)


def scipy_filter(rate):
    # Reconstruct the same normalized Blackman-windowed sinc in SciPy's
    # upsampled time coordinates. Each output has one fractional delay.
    divisor = math.gcd(rate, 16000)
    up, down = 16000 // divisor, rate // divisor
    cutoff = 0.94 * min(1, 16000 / rate)
    radius = math.ceil(32 / cutoff)
    offset = math.ceil(radius * up / down)
    taps = np.arange(2 * radius)
    fir = np.zeros(offset * down + radius * up)
    for phase in range(up):
        x = taps + 1 - radius - phase / up
        angle = np.pi * x / radius
        window = 0.42 + 0.5 * np.cos(angle) + 0.08 * np.cos(2 * angle)
        weights = window * np.sinc(cutoff * x)
        fir[offset * down + (radius - 1 - taps) * up + phase] = weights / weights.sum()
    return fir, up, down, offset


def compare(directory, resample_only=False):
    output = subprocess.check_output(
        ["go", "test", "./audio", "-run", "^TestSignalCompare$", "-v", "-count=1"],
        env={**os.environ, "SIGNAL_COMPARE_DIR": str(directory),
             "GOAI_RESAMPLE_ONLY": "1" if resample_only else "0"},
        text=True,
    )
    print(f"NumPy {np.__version__}, SciPy {scipy.__version__}, soxr {soxr.__version__}")
    if not resample_only:
        import transformers
        from transformers.utils import is_torch_available
        from transformers import WhisperFeatureExtractor
        print(f"Transformers {transformers.__version__}")
        if is_torch_available():
            import torch
            print(f"Transformers default uses PyTorch {torch.__version__}, threads {torch.get_num_threads()}")
    print("case                 GoAI us   reference us    ratio   reference      max error      RMS")
    for line in output.splitlines():
        if not line.startswith("SIGNAL "):
            continue
        _, name, ns = line.split()
        kind, first, second = name.split("-")
        x = np.fromfile(directory / (name + ".in"), dtype="<f4")
        go = np.fromfile(directory / (name + ".out"), dtype="<f4")

        def report(label, result, elapsed):
            np.testing.assert_equal(result.shape, go.shape)
            if not np.isfinite(result).all() or not np.isfinite(go).all():
                raise ValueError(f"{name} produced non-finite samples")
            diff = result.astype(np.float64) - go
            print(f"{name:20} {int(ns)/1000:8.2f} {elapsed/1000:12.2f} "
                  f"{elapsed/int(ns):7.2f}x  {label:12} {np.max(np.abs(diff)):10.3g} "
                  f"{np.sqrt(np.mean(diff**2)):10.3g}")

        if kind == "resample":
            rate = int(first)
            fir, up, down, offset = scipy_filter(rate)
            n = round(len(x) * 16000 / rate)
            result, elapsed = timed(lambda: upfirdn(fir, x, up, down)[offset:offset+n].astype(np.float32))
            np.testing.assert_allclose(result, go, rtol=0, atol=1e-7)
            report("upfirdn", result, elapsed)
            result, elapsed = timed(lambda: soxr.resample(x, rate, 16000, quality="HQ"))
            report("soxr-HQ", result, elapsed)
        else:
            extractor = WhisperFeatureExtractor(feature_size=int(first))
            result, elapsed = timed(lambda: extractor(
                x, sampling_rate=16000, padding=False, truncation=False,
                return_tensors="np").input_features[0].ravel())
            report("Transformers", result, elapsed)
            result, elapsed = timed(lambda: extractor._np_extract_fbank_features(
                x[None, :], "cpu")[0].ravel())
            np.testing.assert_allclose(result, go, rtol=0, atol=1e-5)
            report("HF-NumPy", result, elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resample-only", action="store_true",
                        help="compare twelve sample rates and omit mel features")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        compare(Path(tmp), args.resample_only)
