"""CPU counterpart of BenchmarkAdapterTraining/LoRA (no optimizer step)."""

import statistics
import timeit

import torch


def matrix(m, n):
    return ((torch.arange(m * n) % 127 - 63).float() / 2048).reshape(m, n)


def main():
    torch.set_num_threads(8)
    x = matrix(16, 1024)
    w = matrix(1024, 1024)
    a = matrix(1024, 8).requires_grad_()
    b = matrix(8, 1024).requires_grad_()

    def step():
        y = torch.add(x @ w, (x @ a) @ b, alpha=2)
        return torch.autograd.grad(y, (a, b), torch.ones_like(y))

    for _ in range(50):
        step()
    samples = timeit.repeat(step, number=2000, repeat=7)
    print(torch.__version__, torch.get_num_threads(), "threads")
    print("LoRA median ns/step", round(statistics.median(samples) * 1e9 / 2000))


if __name__ == "__main__":
    main()
