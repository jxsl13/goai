import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import median
import subprocess

root = Path(os.environ["RUNNER_TEMP"])
repo = Path(".")
model = root / "model.gguf"
tokens = [int(x) for x in (repo/"internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt").read_text().split()]
lengths = (64, 256, 512)
inputs = root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in lengths]))
env = dict(os.environ, GOMAXPROCS=str(os.cpu_count()), GOAI_BENCH_MATMUL="cpu")
times = defaultdict(list)
with Path("results/model.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("campaign", "engine", "length", "ns"))
    for campaign, order in enumerate((("before","after"),("after","before"))):
        digs = {}
        for variant in order:
            dest = root/f"{campaign}-{variant}"
            subprocess.run([root/f"go-{variant}", model, inputs, "cpu", "1", dest], env=env, check=True)
            out = []
            for i in range(len(lengths)):
                with (dest/f"case-{i}.f32").open("rb") as f:
                    out.append(hashlib.file_digest(f, "sha256").hexdigest())
            digs[variant] = out
            with (dest/"samples.csv").open() as f:
                for record in csv.DictReader(f):
                    length = lengths[int(record["case"])]
                    writer.writerow((campaign, variant, length, record["ns"]))
                    times[length,variant].append(int(record["ns"])/1e6)
        assert digs["before"] == digs["after"], (campaign, digs)
        stream.flush()
        print("Exact full-vocabulary results", campaign, flush=True)
for length in lengths:
    print(length,*(round(median(times[length,variant]),3) for variant in ("before","after")),flush=True)
