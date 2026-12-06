from pathlib import Path
import csv
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

current, previous, model = sys.argv[1:4]
lengths = (32, 40, 48, 56, 64)
prompts = ([1, 42, 256, 150, 1000, 100], [1, 1001, 2345, 147, 123, 1024, 48])
cases = [(i, n) for i in range(len(prompts)) for n in lengths]
with TemporaryDirectory() as work:
    root = Path(work)
    inputs = root / 'inputs.json'
    inputs.write_text(json.dumps([(prompts[i] * n)[:n] for i, n in cases]))
    env = dict(os.environ, GOMAXPROCS='4', GOAI_BENCH_MATMUL='cpu')
    output = csv.writer(sys.stdout, lineterminator='\n')
    output.writerow(('campaign','engine','prompt','length','sample','ns'))
    for i, order in enumerate(('previous current', 'current previous')*2):
        paths = {name: root/f'{i}-{name}' for name in ('previous','current')}
        for mode in order.split():
            target = paths[mode]
            binary = previous if mode == 'previous' else current
            subprocess.run([binary,model,inputs,'cpu','2',target], env=env, check=True)
            for record in csv.DictReader((target/'samples.csv').open()):
                prompt,length=cases[int(record['case'])]
                output.writerow((i,mode,prompt,length,record['sample'],record['ns']))
        for k in range(len(cases)):
            name = f'case-{k}.f32'
            assert (paths['previous']/name).read_bytes() == (paths['current']/name).read_bytes()
