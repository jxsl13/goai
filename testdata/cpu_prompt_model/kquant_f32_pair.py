import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np

repo = Path.cwd()
root = Path(os.environ["RUNNER_TEMP"])
model = root / "model.gguf"
tokens = [int(x) for x in (repo/"internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt").read_text().split()]
lengths = (64, 256)
inputs = root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in lengths]))
env = dict(os.environ, GOMAXPROCS=str(os.cpu_count()), GOAI_BENCH_MATMUL="cpu")
with Path("results/model.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("campaign", "engine", "length", "ns", "min_cosine", "top_tokens", "max_error"))
    for campaign, order in enumerate((("before","after"),("after","before"))):
        paths = {}
        for variant in order:
            paths[variant] = root/f"{campaign}-{variant}"
            subprocess.run([root/f"go-{variant}", model, inputs, "cpu", "2", paths[variant]], env=env, check=True)
        for i,n in enumerate(lengths):
            a=np.fromfile(paths["before"]/f"case-{i}.f32",'<f4').reshape(n,-1).astype(np.float64)
            for variant in order:
                b=np.fromfile(paths[variant]/f"case-{i}.f32",'<f4').reshape(n,-1).astype(np.float64)
                cosine=float(np.min(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))))
                hits=int(np.sum(a.argmax(1)==b.argmax(1)))
                error=float(np.max(np.abs(a-b)))
                assert cosine >= .9995 and hits >= .97*n, (campaign,variant,n,cosine,hits)
                with (paths[variant]/"samples.csv").open() as f:
                    for row in csv.DictReader(f):
                        if int(row["case"]) == i:
                            writer.writerow((campaign,variant,n,int(row["ns"]),cosine,hits,error))
        stream.flush()
