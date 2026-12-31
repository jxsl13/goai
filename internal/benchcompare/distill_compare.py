"""Eager PyTorch counterpart to BenchmarkDistillTraining."""

import statistics
import timeit

import torch
import torch.nn.functional as F


def distill(batch, vocab, dtype=torch.float32):
    index = torch.arange(batch * vocab, dtype=torch.int32).reshape(batch, vocab)
    student = ((index % 251 - 125).to(dtype) / 64).requires_grad_()
    teacher = (index % 239 - 119).to(dtype) / 64

    def step():
        loss = 4 * F.kl_div(
            F.log_softmax(student / 2, dim=-1),
            F.softmax(teacher / 2, dim=-1),
            reduction="batchmean",
        )
        return torch.autograd.grad(loss, student)

    return step


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for batch, vocab in ((128, 8192), (256, 50000)):
        step = distill(batch, vocab)
        step()
        times = timeit.repeat(step, number=4, repeat=7)
        print(batch, vocab, round(statistics.median(times) * 1e9 / 4), "ns/step")


if __name__ == "__main__":
    main()
