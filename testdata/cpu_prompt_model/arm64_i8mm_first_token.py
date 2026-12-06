import os
import json
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import subprocess
import numpy as np

repo=Path.cwd()
root=Path(os.environ["RUNNER_TEMP"])
lib=Path(os.environ["LLAMA_LIBDIR"])
model=root/"model.gguf"
sizes=(17,33,65,257)
tokens=[int(x) for x in (repo/"internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt").read_text().split()]
inputs=root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in sizes]))
cores=os.environ["GOAI_CORES"]
env=dict(os.environ,GOMAXPROCS=cores,OPENBLAS_NUM_THREADS="1")
variants=("goai","llama")
times=defaultdict(list)
with Path("results/peers.csv").open("w") as file:
    writer=csv.writer(file)
    writer.writerow(("rotation","engine","prompt","ns","top","peerCosine"))
    for rep in range(4):
        go=root/f"{rep}-goai.csv"
        cpp=root/f"{rep}-llama"
        for name in variants if rep%2==0 else variants[::-1]:
            args=[root/"goai",model,inputs,"2",go] if name=="goai" else [root/"llama",lib,model,inputs,cpp,"auto",cores,"2"]
            with Path(f"results/{rep}-{name}.log").open("w") as log:
                subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for i,n in enumerate(sizes):
            a=np.fromfile(f"{go}-{n}.f64","<f8")
            b=np.fromfile(cpp/f"case-{i}.f32","<f4").astype(np.float64)
            cos=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
            for name,path,field,expected in (("goai",go,"tokens",n),("llama",cpp/"samples.csv","case",i)):
                with path.open() as stream:
                    for row in csv.DictReader(stream):
                        if int(row[field])==expected:
                            times[n,name].append(int(row["ns"])/1e6)
                            writer.writerow((rep,name,n,row["ns"],row["top"],cos))
        file.flush()
    for n in sizes:
        print(n,*(round(median(times[n,e]),3) for e in variants))
