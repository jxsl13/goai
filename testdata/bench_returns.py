"""One-worker trajectory comparisons on the exact buffers exported by Go."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
from timeit import Timer

from numba import njit
import numpy as np
from scipy.signal import lfilter


@njit(fastmath={"contract"})
def discount(out, rewards, gamma):
    steps, envs = rewards.shape
    if envs == 1:
        acc = 0.0
        for t in range(steps - 1, -1, -1):
            acc = rewards[t, 0] + gamma * acc
            out[t, 0] = acc
        return
    out[-1] = rewards[-1]
    for t in range(steps - 2, -1, -1):
        for j in range(envs):
            out[t, j] = rewards[t, j] + gamma * out[t + 1, j]


@njit(fastmath={"contract"})
def gae(adv, targets, rewards, values, dones, nv, nd, gamma, lam):
    steps, envs = rewards.shape
    if envs == 1:
        acc, following, done = 0.0, nv[0], nd[0]
        for t in range(steps - 1, -1, -1):
            active = 0.0 if done else 1.0
            delta = rewards[t, 0] + gamma * following * active - values[t, 0]
            acc = delta + gamma * lam * active * acc
            adv[t, 0] = acc
            targets[t, 0] = acc + values[t, 0]
            following = values[t, 0]
            if t:
                done = dones[t - 1, 0]
        return
    for j in range(envs):
        active = 0.0 if nd[j] else 1.0
        adv[-1, j] = rewards[-1, j] + gamma * nv[j] * active - values[-1, j]
        targets[-1, j] = adv[-1, j] + values[-1, j]
    for t in range(steps - 2, -1, -1):
        for j in range(envs):
            active = 0.0 if dones[t, j] else 1.0
            delta = rewards[t, j] + gamma * values[t + 1, j] * active - values[t, j]
            adv[t, j] = delta + gamma * lam * active * adv[t + 1, j]
            targets[t, j] = adv[t, j] + values[t, j]


def timing(fn, rounds):
    fn()
    timer = Timer(fn)
    runs = 1
    while timer.timeit(runs) < 0.02:
        runs *= 2
    return round(median(timer.repeat(rounds, runs)) * 1e9 / runs, 2)


def compare(args, directory):
    env = dict(os.environ, GOAI_ROLLOUT_DIR=directory, GOMAXPROCS="1")
    subprocess.run([args.binary, "-test.run=^TestExportRollout$"], env=env,
                   stdout=subprocess.DEVNULL, check=True)
    raw = subprocess.check_output([
        args.binary, "-test.run=^$", "-test.bench=^BenchmarkRolloutBatch$",
        "-test.benchtime=100ms", f"-test.count={args.rounds}"], env=env, text=True)
    times = {}
    pattern = r"^BenchmarkRolloutBatch/(\w+)/(\w+)\s+\d+\s+([\d.]+) ns/op"
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "steps", "envs", "operation", "go_ns", "numba_ns",
                     "scipy_ns", "max_absolute_error"])
    shapes = {"short": (64, 1), "single": (4096, 1), "long": (65536, 1),
              "odd": (129, 7), "vector": (128, 32), "wide": (512, 128),
              "parallel": (1024, 512)}
    for case, (steps, envs) in shapes.items():
        with (Path(directory) / (case + ".bin")).open("rb") as f:
            def read(dtype="<f8"):
                return np.fromfile(f, dtype, steps * envs).reshape(steps, envs)

            r, v, d = read(), read(), read(np.bool_)
            nv = np.fromfile(f, "<f8", envs)
            nd = np.fromfile(f, np.bool_, envs)
            g, a, b = read(), read(), read()
            if f.read(1):
                raise ValueError(f"unexpected data for {case}")
        x, y = np.empty_like(r), np.empty_like(r)
        for op in ("discount", "gae"):
            scipy_ns = ""
            if op == "discount":
                numba_ns = timing(lambda: discount(x, r, .99), args.rounds)

                def filtered():
                    return lfilter([1.0], [1.0, -.99], r[::-1], axis=0)[::-1]

                scipy_ns = timing(filtered, args.rounds)
                pairs = [(g, x), (g, filtered())]
            else:
                numba_ns = timing(lambda: gae(x, y, r, v, d, nv, nd, .99, .95), args.rounds)
                pairs = [(a, x), (b, y)]
            for actual, ref in pairs:
                np.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)
            error = max(np.max(np.abs(actual - ref)) for actual, ref in pairs)
            samples = times[case, op]
            if len(samples) != args.rounds:
                raise ValueError(f"missing samples for {case} {op}")
            writer.writerow([case, steps, envs, op, median(samples), numba_ns, scipy_ns, error])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--rounds", type=int, default=5)
    with tempfile.TemporaryDirectory() as tmp:
        compare(parser.parse_args(), tmp)
