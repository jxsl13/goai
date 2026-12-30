"""Interleave original and updated CPU and BLAS embedding training binaries.

Run at repository root with four absolute autograd test binary paths.
"""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F

import checkpoint_compare


def fixture(name):
    suite, case = name.split("/")
    if suite == "CheckpointAdapter":
        return checkpoint_compare.fixture(name)
    sizes = case.split("-")
    vocab, width, tokens = (int(s[1:]) for s in sizes[:3])
    tied = suite == "TiedEmbedding"
    i = torch.arange(vocab * width, dtype=torch.int32)
    table = ((i % 251 - 125).float() / (1024 if tied else 64)).view(vocab, width)
    table.requires_grad_()
    if tied:
        ids = torch.arange(tokens) % 13 * 101
        target = (torch.arange(tokens) + 1) % 13 * 101

        def step():
            x = F.embedding(ids, table)
            out = F.cross_entropy(x @ table.t(), target)
            return out, torch.autograd.grad(out, table)[0]

        return step

    parts = int(sizes[3][1:])
    activate = sizes[4] == "acttrue"
    ids = [(torch.arange(tokens) % 31 * 101 + i % 3 * 17) % vocab for i in range(parts)]
    j = torch.arange(parts * tokens * width, dtype=torch.int32)
    cot = ((j % 239 - 119).float() / 64).view(-1, width)

    def step():
        outputs = []
        for index in ids:
            x = F.embedding(index, table)
            outputs.append(F.silu(x) if activate else x)
        out = outputs[0] if parts == 1 else torch.cat(outputs)
        return out, torch.autograd.grad(out, table, cot)[0]

    return step


def main():
    before, after, blas_before, blas_after = sys.argv[1:]
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads", file=sys.stderr)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for trial in range(1, 9):
        variants = [("before", before), ("after", after),
                    ("blas-before", blas_before), ("blas-after", blas_after)]
        if trial % 2 == 0:
            variants.reverse()
        cases = []
        for label, binary in variants:
            prefix = "BLAS" if label.startswith("blas") else ""
            pattern = f"^Benchmark{prefix}(SharedEmbedding|TiedEmbedding|CheckpointAdapter)$/(^v|^16-split-all$)"
            lines = subprocess.check_output(
                [binary, "-test.run=^$", f"-test.bench={pattern}", "-test.benchtime=16x",
                 "-test.cpu=8", "-test.benchmem"], cwd="autograd", text=True,
                env=dict(os.environ, GOMAXPROCS="8"),
            )
            names = []
            for line in lines.splitlines():
                if line.startswith("Benchmark"):
                    bench, _, ns, _, size, *_ = line.split()
                    name = bench.removeprefix("Benchmark" + prefix).removesuffix("-8")
                    names.append(name)
                    out.writerow((trial, label, name, ns, size))
            assert len(names) == 9 and (not cases or cases == names)
            cases = names
        for name in cases:
            step = fixture(name)
            step()
            ns = round(timeit.timeit(step, number=16) * 1e9 / 16)
            out.writerow((trial, "torch", name, ns, ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
