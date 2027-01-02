"""Time policy extraction and deterministic online TD episodes on identical tables."""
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
import torch
from threadpoolctl import threadpool_limits

SHAPES = {"tiny": (8, 2), "grid": (64, 4), "medium": (512, 8),
          "large": (4096, 4), "long": (32768, 8), "actions": (512, 64),
          "wide": (1024, 256), "bandit": (256, 1024)}
EPISODES = 32


def seed(n, k):
    i, j = np.ogrid[:n, :k]
    return (((i + 1)*37 + (j + 3)*79 + i*j*17) % 211 - 105) / 128.


def rollout(q, obs, sarsa, indexed):
    """Use Python control flow with NumPy reductions and scalar TD updates."""
    n = len(q)
    state = n // 3
    if not indexed:
        obs[state] = 1.
        state = int(obs.argmax())
    reward_sum = 0.
    if sarsa:
        action = int(q[state].argmax())
    for step in range(256):
        if not sarsa:
            action = int(q[state].argmax())
        nxt = (state*17 + 3*action + 5) % n
        reward = ((nxt + action) % 9 - 4) / 8.
        reward_sum += reward
        if not indexed:
            obs[state] = 0.
            obs[nxt] = 1.
        target = reward
        if step != 255:
            if not indexed:
                nxt = int(obs.argmax())
            if sarsa:
                next_action = int(q[nxt].argmax())
                target += .5 * float(q[nxt, next_action])
            else:
                target += .5 * float(q[nxt].max())
        old = float(q[state, action])
        q[state, action] = old + .5 * (target - old)
        state = nxt
        if sarsa and step != 255:
            action = next_action
    if not indexed:
        obs[state] = 0.
    return reward_sum


def measure_policy(run, expected, rounds):
    np.testing.assert_array_equal(run(), expected)
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        for _ in range(32):
            run()
        samples.append((perf_counter_ns() - start) / 32)
    return median(samples)


def measure_episode(values, expected, sarsa, indexed, rounds):
    obs = np.zeros(len(values))
    times = []
    for _ in range(rounds + 1):
        q = values.copy()
        start = perf_counter_ns()
        rewards = [rollout(q, obs, sarsa, indexed) for _ in range(EPISODES)]
        times.append((perf_counter_ns() - start) / EPISODES)
        np.testing.assert_array_equal(rewards, expected[0])
        np.testing.assert_array_equal(q, expected[1])
        np.testing.assert_array_equal(q.argmax(axis=1), expected[2])
    return median(times[1:])


def measure_native(args, values, expected, sarsa):
    n, k = values.shape
    raw = subprocess.check_output(
        [args.native, str(n), str(k), str(int(sarsa)), str(args.rounds)],
        input=values.tobytes())
    records = np.frombuffer(raw, dtype=np.float64).reshape(args.rounds + 1, EPISODES + n*k + 1)
    for record in records:
        np.testing.assert_array_equal(record[:EPISODES], expected[0])
        np.testing.assert_array_equal(record[EPISODES:-1].reshape(n, k), expected[1])
    return median(records[1:, -1])


def compare(args, directory):
    env = dict(os.environ, GOAI_TD_DIR=str(directory), GOMAXPROCS=str(args.workers))
    subprocess.run([args.binary, "-test.run=^TestExportTabular$"], env=env, check=True,
                   stdout=subprocess.DEVNULL)
    raw = subprocess.check_output(
        [args.binary, "-test.run=^$", "-test.bench=^BenchmarkTabularWorkload$/.*/^(policy|reuse|q-.*|sarsa-.*)$",
         f"-test.benchtime={EPISODES}x", f"-test.count={args.rounds+1}"], env=env, text=True)
    pattern = r"^BenchmarkTabularWorkload/(\w+)/(policy|reuse|(?:q|sarsa)-(?:index|onehot|direct))(?:-\d+)?\s+\d+\s+([\d.]+) ns/op"
    times = {}
    for case, op, ns in re.findall(pattern, raw, re.M):
        times.setdefault((case, op), []).append(float(ns))

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "states", "actions", "operation", "workers", "go_ns",
                     "numpy_ns", "torch_ns"] + (["cpp_ns"] if args.native else []))

    for case, (n, k) in SHAPES.items():
        def emit(op, numpy_ns, torch_ns="", cpp_ns=""):
            samples = times[case, op]
            if len(samples) != args.rounds + 1:
                raise ValueError(f"missing samples for {case} {op}")
            writer.writerow([case, n, k, op, args.workers, median(samples[1:]), numpy_ns, torch_ns]
                            + ([cpp_ns] if args.native else []))

        values = seed(n, k)
        data = torch.from_numpy(values)
        for method in ("q", "sarsa"):
            with (directory / f"{case}-{method}-0.bin").open("rb") as stream:
                policy = np.fromfile(stream, "<i8", n)
                rewards = np.fromfile(stream, "<f8", EPISODES)
                q = np.fromfile(stream, "<f8", n*k).reshape(n, k)
                final = np.fromfile(stream, "<i8", n)
                if stream.read():
                    raise ValueError(f"unexpected trailing data for {case}")
            np.testing.assert_array_equal(values.argmax(axis=1), policy)
            if method == "q":
                emit("policy", measure_policy(lambda: values.argmax(axis=1), policy, args.rounds),
                     measure_policy(lambda: data.argmax(dim=1), policy, args.rounds))
                if (case, "reuse") in times:
                    out = np.empty(n, dtype=np.int64)
                    target = torch.empty(n, dtype=torch.int64)
                    emit("reuse", measure_policy(lambda: values.argmax(axis=1, out=out), policy, args.rounds),
                         measure_policy(lambda: torch.argmax(data, dim=1, out=target), policy, args.rounds))
            for encoding in ("index", "onehot"):
                cpp_ns = ""
                if args.native and encoding == "index":
                    cpp_ns = measure_native(args, values, (rewards, q), method == "sarsa")
                numpy_ns = measure_episode(values, (rewards, q, final), method == "sarsa",
                                           encoding == "index", args.rounds)
                emit(f"{method}-{encoding}", numpy_ns, cpp_ns=cpp_ns)
                if encoding == "index" and (case, f"{method}-direct") in times:
                    emit(f"{method}-direct", numpy_ns, cpp_ns=cpp_ns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=lambda p: str(Path(p).resolve()))
    parser.add_argument("--native", type=lambda p: str(Path(p).resolve()),
                        help="compiled bench_tabular_native.cpp for indexed episodes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1 or args.workers < 1:
        parser.error("workers and rounds must be positive")
    with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=args.workers):
        torch.set_num_threads(args.workers)
        compare(args, Path(tmp))
