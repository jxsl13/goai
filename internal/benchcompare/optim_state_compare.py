"""Compare independent AdamW state snapshots and restores on CPU."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import timeit

import torch
from safetensors.torch import load_file, save_file


def fixture(case, path, foreach):
    op, shape = case.split("-")
    count, rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    state = {"param_count": torch.tensor([count], dtype=torch.float64),
             "t": torch.tensor([23], dtype=torch.float64)}
    for i in range(count):
        for j, key in enumerate(("m", "v")):
            x = ((idx + i + j) % 251).double() / 256
            if op == "transpose":
                x = x.t().contiguous().t()
            if op == "bf16":
                x = x.bfloat16()
            state[f"{key}/{i}"] = x
    if op == "snapshot":
        return lambda: {k: v.clone() for k, v in state.items()}
    if op == "file":
        save_file(state, path, metadata={"format": "goai-optimizer-state"})
    keys = list(state)
    targets = [torch.empty(v.shape, dtype=torch.float64) for v in state.values()]
    sources = list(state.values())

    def restore():
        src = sources
        if op == "file":
            loaded = load_file(path)
            src = [loaded[k] for k in keys]
        if foreach:
            torch._foreach_copy_(targets, src)
        else:
            for dst, value in zip(targets, src):
                dst.copy_(value)
        return targets

    restore()
    for dst, value in zip(targets, sources):
        assert torch.equal(dst, value.double())
    return restore


def main():
    before, after = sys.argv[1:]
    arms = [("before", before), ("after", after), ("copy", None), ("foreach", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    count = 6
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "state.safetensors"
        cases = []
        for threads in (1, 8):
            torch.set_num_threads(threads)
            for trial in range(1, 9):
                for label, binary in arms[::1 if trial % 2 else -1]:
                    if binary is None:
                        for case in cases:
                            if label == "foreach" and case.startswith("snapshot"):
                                continue
                            op = fixture(case, path, label == "foreach")
                            op()
                            ns = round(timeit.timeit(op, number=count) * 1e9 / count)
                            out.writerow((threads, trial, label, case, ns, "", ""))
                        continue
                    lines = subprocess.check_output(
                        [binary, "-test.run=^$", "-test.bench=^BenchmarkAdamCheckpoint$",
                         f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                        text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                    seen = []
                    for line in lines.splitlines():
                        if line.startswith("Benchmark"):
                            name, _, ns, _, size, _, allocs, *_ = line.split()
                            case = name.split("/")[1].removesuffix(f"-{threads}")
                            seen.append(case)
                            out.writerow((threads, trial, label, case, ns, size, allocs))
                    assert seen and (not cases or cases == seen)
                    cases = seen
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
