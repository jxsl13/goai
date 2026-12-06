from pathlib import Path
import csv
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

current, previous, model = sys.argv[1:4]
lengths = (1, 8, 24, 32)
ids = [1, 42, 256, 150, 1000, 100]
with TemporaryDirectory() as work:
    root = Path(work)
    inputs = root / 'inputs.json'
    inputs.write_text(json.dumps([(ids * length)[:length] for length in lengths]))
    env = dict(os.environ, GOMAXPROCS='4', GOAI_BENCH_MATMUL='cpu')
    output = csv.writer(sys.stdout, lineterminator='\n')
    output.writerow(('campaign','engine','length','sample','bytes','mallocs'))
    for i, order in enumerate(('previous current', 'current previous')):
        paths = {name: root/f'{i}-{name}' for name in ('previous','current')}
        for mode in order.split():
            target = paths[mode]
            binary = previous if mode == 'previous' else current
            subprocess.run([binary,model,inputs,'cpu','3',target], env=env, check=True)
            for record in csv.DictReader((target/'heap.csv').open()):
                output.writerow((i,mode,lengths[int(record['case'])],record['sample'],record['bytes'],record['mallocs']))
        for k in range(len(lengths)):
            name = f'case-{k}.f32'
            assert (paths['previous']/name).read_bytes() == (paths['current']/name).read_bytes()
