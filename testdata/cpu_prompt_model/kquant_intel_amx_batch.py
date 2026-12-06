import csv
import json
import os
from pathlib import Path
import subprocess
import numpy as np

repo = Path.cwd()
root = Path(os.environ["RUNNER_TEMP"])
model = root/"model.gguf"
tokens = [int(x) for x in (repo/"internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt").read_text().split()]
lengths = (17, 33, 65, 257)
inputs = root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in lengths]))
env = dict(os.environ, GOMAXPROCS=str(os.cpu_count()), GOAI_BENCH_MATMUL="cpu")
engines = ("amx", "llama")
with Path("results/peers.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("rotation", "engine", "length", "ns", "peer_cosine", "top_tokens"))
    for rotation in range(3):
        order = engines if rotation % 2 == 0 else engines[::-1]
        paths = {}
        for variant in order:
            dest = root/f"{rotation}-{variant}"
            paths[variant] = dest
            if variant == "llama":
                args = [root/"llama-cpu", os.environ["LLAMA_LIBDIR"], model, inputs, dest, "auto", str(os.cpu_count()), "2"]
            else:
                args = [root/"go-amx", model, inputs, "cpu", "2", dest]
            worker_env = dict(env, GOAI_Q8K_EXPERIMENT_X86_BATCH="1" if variant == "amx" else "0")
            with Path(f"results/{rotation}-{variant}.log").open("w") as log:
                subprocess.run(args, env=worker_env, check=True, stdout=log, stderr=subprocess.STDOUT)
        for i,n in enumerate(lengths):
            a,b = [np.fromfile(paths[v]/f"case-{i}.f32",'<f4').reshape(n,-1).astype(np.float64) for v in engines]
            cosine=float(np.min(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))))
            hits=int(np.sum(a.argmax(1)==b.argmax(1)))
            for variant in engines:
                with (paths[variant]/"samples.csv").open() as f:
                    for row in csv.DictReader(f):
                        if int(row["case"]) == i:
                            writer.writerow((rotation,variant,n,int(row["ns"]),cosine,hits))
        stream.flush()
        print("completed peer rotation",rotation,flush=True)
