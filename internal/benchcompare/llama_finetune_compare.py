"""Measure preparation and warmed updates with identical frozen blocks."""

import sys

from llama_half_compare import fixture
from llama_step_compare import run_trials


def prepared(dtype, frozen, mode):
    return fixture(dtype + "-128x128x4096x6", mode, supervised=16, frozen=frozen)


if __name__ == "__main__":
    binary, *pilot = sys.argv[1:]
    arms = [("recompute", binary), ("prepare", binary), ("reuse", binary),
            ("native", None), ("fp32", None)]
    if pilot:
        arms.insert(2, ("pilot", pilot[0]))
    run_trials(arms, "BenchmarkLlamaFineTune",
               {"recompute": "Recompute", "prepare": "Prepare"}, "Reuse", 6, prepared)
