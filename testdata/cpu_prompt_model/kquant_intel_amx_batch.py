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
lengths = (32, 64, 256)
inputs = root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in lengths]))
env = dict(os.environ, GOMAXPROCS=str(os.cpu_count()), GOAI_BENCH_MATMUL="cpu")
engines = ("exact", "simd", "amx", "llama")
with Path("results/peers.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("campaign", "engine", "length", "ns", "min_cosine", "top_tokens", "max_error"))
    for campaign in range(len(engines)):
        paths = {}
        for variant in engines[campaign:] + engines[:campaign]:
            dest = root/f"{campaign}-{variant}"
            paths[variant] = dest
            if variant == "llama":
                args = [root/"llama-cpu", os.environ["LLAMA_LIBDIR"], model, inputs, dest, "auto", str(os.cpu_count()), "1"]
            else:
                binary = "simd" if variant == "amx" else variant
                args = [root/f"go-{binary}", model, inputs, "cpu", "1", dest]
            worker_env = dict(env, GOAI_Q8K_EXPERIMENT_X86_BATCH="1" if variant == "amx" else "0")
            with Path(f"results/{campaign}-{variant}.log").open("w") as log:
                subprocess.run(args, env=worker_env, check=True, stdout=log, stderr=subprocess.STDOUT)
        for i,n in enumerate(lengths):
            a=np.fromfile(paths["exact"]/f"case-{i}.f32",'<f4').reshape(n,-1).astype(np.float64)
            assert (paths["amx"]/f"case-{i}.f32").read_bytes() != (paths["simd"]/f"case-{i}.f32").read_bytes(), "AMX worker selected the ordinary SIMD backend"
            for variant in engines:
                b=np.fromfile(paths[variant]/f"case-{i}.f32",'<f4').reshape(n,-1).astype(np.float64)
                cosine=float(np.min(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))))
                hits=int(np.sum(a.argmax(1)==b.argmax(1)))
                error=float(np.max(np.abs(a-b)))
                if variant == "amx":
                    assert cosine >= .99 and hits >= .95*n, (campaign,variant,n,cosine,hits)
                if variant == "simd":
                    assert cosine >= .9995 and hits >= .97*n, (campaign,variant,n,cosine,hits)
                with (paths[variant]/"samples.csv").open() as f:
                    for row in csv.DictReader(f):
                        if int(row["case"]) == i:
                            writer.writerow((campaign,variant,n,int(row["ns"]),cosine,hits,error))
        stream.flush()
