"""Measure dense and strided gather with the same rows as BenchmarkEmbedViews."""

import statistics
import timeit

import torch


def gathers():
    rows, cols = 32768, 512
    ids = torch.arange(16) % 13 * 2357
    for name, shape in (
        ("dense", (rows, cols)),
        ("offset", (rows + 1, cols)),
        ("padded", (rows, cols + 3)),
        ("transposed", (cols, rows)),
    ):
        table = torch.arange(shape[0] * shape[1], dtype=torch.int32)
        table = ((table % 251 - 125).float() / 256).reshape(shape)
        if name == "offset":
            table = table[1:]
        elif name == "padded":
            table = table[:, 1 : cols + 1]
        elif name == "transposed":
            table = table.T
        yield name, lambda table=table: torch.nn.functional.embedding(ids, table)


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for name, run in gathers():
        for _ in range(50):
            run()
        times = timeit.repeat(run, number=5000, repeat=7)
        print(name, round(statistics.median(times) * 1e9 / 5000), "ns/op")


if __name__ == "__main__":
    main()
