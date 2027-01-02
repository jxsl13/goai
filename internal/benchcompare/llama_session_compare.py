"""Time equally frozen AdamW updates with matching GoAI optimizer precision."""

import sys

from llama_finetune_compare import prepared
from llama_step_compare import run_trials


if __name__ == "__main__":
    binary, *pilot = sys.argv[1:]
    arms = [("separate", binary), ("session", binary),
            ("native", None), ("fp32", None)]
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    run_trials(arms, "BenchmarkLlamaFineTuneSession",
               {"separate": "Separate"}, "Session", 6, prepared)
