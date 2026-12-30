"""Eager PyTorch GaLore equations for the fixed-basis Go benchmark."""

import statistics
import timeit

import torch


def make_step(rows, cols, rank):
    index = torch.arange(rows * cols).view(rows, cols)
    weight = (index % 251 - 125).float() / 256
    grad = (index % 239 - 119).float() / 1024
    basis = torch.tensor(
        [[(1 - 2 * ((j & k).bit_count() % 2)) / 16 for j in range(256)]
         for k in range(rank)], dtype=torch.float64
    )
    left = rows <= cols
    shape = (rank, cols) if left else (rows, rank)
    m = torch.zeros(shape, dtype=torch.float64)
    v = torch.zeros_like(m)
    t = 0

    def step():
        nonlocal t
        t += 1
        reduced = basis @ grad.double() if left else grad.double() @ basis.T
        m.mul_(0.9).add_(reduced, alpha=1 - 0.9)
        v.mul_(0.999).addcmul_(reduced, reduced, value=1 - 0.999)
        denom = torch.div(v, 1 - 0.999**t).sqrt_().add_(1e-8)
        update = torch.div(m, 1 - 0.9**t).div_(denom)
        a, b = (basis.T, update) if left else (update, basis)
        weight.copy_(weight.double().addmm_(a, b, alpha=-0.001 * 0.25))

    return step


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for rows, cols in ((256, 4096), (4096, 256)):
        for rank in (16, 128):
            samples = []
            for _ in range(7):
                step = make_step(rows, cols, rank)
                step()
                samples.append(timeit.timeit(step, number=4) * 1e9 / 4)
            print(rows, cols, rank, statistics.median(samples), "ns/step")


if __name__ == "__main__":
    main()
