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
variants=("goai-before","goai-after","llama")
times=defaultdict(list)
with Path("results/peers.csv").open("w") as file:
    writer=csv.writer(file)
    writer.writerow(("rotation","engine","prompt","ns","top","peerCosine"))
    for rep in range(3):
        gos={e:root/f"{rep}-{e}.csv" for e in variants[:2]}
        cpp=root/f"{rep}-llama"
        for name in variants[rep:]+variants[:rep]:
            args=[root/name,model,inputs,"2",gos[name]] if name in gos else [root/"llama",lib,model,inputs,cpp,"auto",cores,"2"]
            with Path(f"results/{rep}-{name}.log").open("w") as log:
                subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        for i,n in enumerate(sizes):
            a,c=[np.fromfile(f"{p}-{n}.f64","<f8") for p in gos.values()]
            b=np.fromfile(cpp/f"case-{i}.f32","<f4").astype(np.float64)
            assert np.array_equal(a,c), (rep,n)
            cos=float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
            for name,path,field,expected in [(e,f,"tokens",n) for e,f in gos.items()]+[("llama",cpp/"samples.csv","case",i)]:
                with path.open() as stream:
                    for row in csv.DictReader(stream):
                        if int(row[field])==expected:
                            times[n,name].append(int(row["ns"])/1e6)
                            writer.writerow((rep,name,n,row["ns"],row["top"],cos))
        file.flush()
    for n in sizes:
        print(n,*(round(median(times[n,e]),3) for e in variants))
