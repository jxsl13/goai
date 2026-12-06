import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from collections import defaultdict

root=Path(os.environ["RUNNER_TEMP"])
repo=Path.cwd()
tokens=[int(x) for x in (repo/"internal/benchcompare/leadership/evidence/tinyllama-cpu-matched-20261203/tokens.txt").read_text().split()]
sizes=(17,33,65,257)
inputs=root/"inputs.json"
inputs.write_text(json.dumps([(tokens*n)[:n] for n in sizes]))
env=dict(os.environ,GOMAXPROCS=os.environ["GOAI_CORES"])
times=defaultdict(list)
variants=("baseline","candidate","simd")
with Path("results/peers.csv").open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(("rotation","engine","prompt","ns","top","hash"))
    for i,order in enumerate((variants,variants[::-1])):
        data={}
        for name in order:
            dest=root/f"{i}-{name}.csv"
            subprocess.run([root/f"go-{name}",root/"model.gguf",inputs,"1",dest],env=env,check=True)
            data[name]=list(csv.DictReader(dest.open()))
        for j,n in enumerate(sizes):
            exact=data["baseline"][j]
            same=data["candidate"][j]
            assert exact["sha256"]==same["sha256"], (n,exact,same)
            simd=data["simd"][j]
            assert exact["top"]==simd["top"], (n,exact,simd)
            for name in variants:
                entry=data[name][j]
                times[n,name].append(int(entry["ns"])/1e6)
                writer.writerow((i,name,n,entry["ns"],entry["top"],entry["sha256"]))
        stream.flush()
    for n in sizes:
        print(n,*(round(median(times[n,e]),3) for e in variants))
