"""Interleave full GQA training passes on identical CPU inputs."""

import sys

from half_tape_trials import run_trials
from mha_half_compare import fixture


if __name__ == "__main__":
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("native", None)]
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    run_trials("BenchmarkGroupedAttention", fixture, 5, 14, arms)
