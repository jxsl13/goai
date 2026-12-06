import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(os.environ["RUNNER_TEMP"])
lengths = (256, 257, 384, 512)
inputs = root / "prompts.json"
inputs.write_text(json.dumps([[1 + (i*7919 % 48000) for i in range(length)] for length in lengths]))
env = dict(os.environ, GOMAXPROCS=str(os.cpu_count()))
with Path("results/model.csv").open("w", newline="") as output:
    rows = csv.writer(output)
    rows.writerow(("campaign", "engine", "length", "sample", "ns"))
    for campaign, variants in enumerate((("before", "after"), ("after", "before"))):
        for variant in variants:
            destination = root / variant
            subprocess.run(
                [root / f"go-{variant}", root / "model", inputs, "cpu", "1", destination],
                env=env,
                check=True,
            )
            with (destination / "samples.csv").open() as samples:
                for record in csv.DictReader(samples):
                    rows.writerow((campaign, variant, lengths[int(record["case"])], record["sample"], record["ns"]))
        for case in range(len(lengths)):
            with (root / "before" / f"case-{case}.f32").open("rb") as a, (root / "after" / f"case-{case}.f32").open("rb") as b:
                assert hashlib.file_digest(a,"sha256").digest() == hashlib.file_digest(b,"sha256").digest(), (campaign, lengths[case])
        output.flush()
        print("Exact logit comparison passed for campaign", campaign, flush=True)
