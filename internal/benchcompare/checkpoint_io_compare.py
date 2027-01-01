"""Compare warm safetensors I/O with independent, materialized outputs."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import timeit

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from optim_state_compare import fixture as adam_fixture


def fixture(case, path):
    if case.startswith("file-"):
        return adam_fixture(case, path, False)
    op, dtype, shape = case.split("-")
    count, rows, cols = map(int, shape.split("x"))
    values = (torch.arange(rows * cols) % 251).view(rows, cols)
    if dtype == "bf16":
        x = values.short().view(torch.bfloat16)
    else:
        x = values.double() if dtype == "f64" else values.float()
    tensors = {f"p{i:02}": x.clone() for i in range(count)}
    save_file(tensors, path)

    def run():
        if op == "save":
            save_file(tensors, path)
        elif op == "single":
            with safe_open(path, framework="pt") as f:
                return f.get_tensor("p00").clone()
        else:
            return {k: v.clone() for k, v in load_file(path).items()}

    return run


def main():
    before, after, adam_before, adam_after = sys.argv[1:]
    arms = [("before", before, adam_before), ("after", after, adam_after),
            ("torch", None, None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    count = 3
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "state.safetensors"
        cases = []
        for threads in (1, 8):
            torch.set_num_threads(threads)
            for trial in range(1, 9):
                for label, binary, adam in arms[::1 if trial % 2 else -1]:
                    if binary is None:
                        for case in cases:
                            run = fixture(case, path)
                            run()
                            ns = round(timeit.timeit(run, number=count) * 1e9 / count)
                            out.writerow((threads, trial, label, case, ns, "", ""))
                        continue
                    seen = []
                    for exe, cwd, bench in ((binary, "format/safetensors", "^BenchmarkCheckpointIO$"),
                                            (adam, "nn", "^BenchmarkAdamCheckpoint$/file-")):
                        lines = subprocess.check_output(
                            [exe, "-test.run=^$", f"-test.bench={bench}",
                             f"-test.benchtime={count}x", "-test.benchmem"], cwd=cwd,
                            text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                        for line in lines.splitlines():
                            if line.startswith("Benchmark"):
                                name, _, ns, _, size, _, allocs, *_ = line.split()
                                case = name.split("/")[1].removesuffix(f"-{threads}")
                                seen.append(case)
                                out.writerow((threads, trial, label, case, ns, size, allocs))
                    assert len(seen) == 16 and (not cases or cases == seen)
                    cases = seen
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
