import csv
import hashlib
import os
from pathlib import Path
import subprocess

root = Path(os.environ["RUNNER_TEMP"])
tokens = Path("internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt")
with Path("results/model.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("workers", "campaign", "engine", "prefix", "steps", "sample", "ns"))
    for workers in (1, os.cpu_count()):
        env = dict(os.environ, GOMAXPROCS=str(workers))
        for campaign in range(4):
            versions = ("before", "after")
            if campaign % 2:
                versions = versions[::-1]
            hashes = {}
            for version in versions:
                out = root / version
                subprocess.run([root/f"go-{version}", root/"model.gguf", tokens, out, "3"], check=True, env=env)
                with (out/"logits.f32").open("rb") as logits:
                    hashes[version] = hashlib.file_digest(logits, "sha256").digest()
                with (out/"samples.csv").open() as samples:
                    for sample in csv.DictReader(samples):
                        writer.writerow((workers, campaign, version, sample["prefix"], sample["steps"], sample["sample"], sample["ns"]))
            assert hashes["before"] == hashes["after"], (workers, campaign)
            stream.flush()
