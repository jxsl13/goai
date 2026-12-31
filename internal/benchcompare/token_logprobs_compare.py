"""Eager PyTorch CPU equivalents of BenchmarkPreferenceLogProbs."""

import statistics
import timeit

import torch
import torch.nn.functional as F


def cases(rows, vocab, padding=0, masked=False):
    index = torch.arange(rows * vocab, dtype=torch.int64).view(rows, vocab)
    logits = ((index * 131 + 7) % 1000).float() / 500
    if padding:
        padded = torch.zeros(rows, vocab + padding)
        padded[:, :vocab] = logits
        logits = padded[:, :vocab]
    targets = torch.arange(rows) * 977 % vocab
    if masked:
        logits[torch.arange(rows), (targets + 1) % 2] = -torch.inf
    cot = (torch.arange(rows) % 17 - 8).float() / 16
    train = logits.detach().requires_grad_()
    old = torch.full((rows,), -10.0)
    ref = torch.full((rows,), -10.25)

    def grpo(lp):
        ratio = (lp - old).exp()
        surrogate = torch.minimum(ratio * cot, ratio.clamp(0.8, 1.2) * cot)
        delta = ref - lp
        loss = (0.04 * (delta.exp() - delta - 1) - surrogate).mean()
        return torch.autograd.grad(loss, train)

    def gather(z):
        return z.log_softmax(1).gather(1, targets[:, None]).squeeze(1)

    def ce(z):
        return -F.cross_entropy(z, targets, reduction="none")

    for name, op in (("gather", gather), ("ce", ce)):
        yield name, "forward", lambda op=op: op(logits)
        yield name, "training", lambda op=op: torch.autograd.grad(op(train), train, cot)
        yield name, "grpo", lambda op=op: grpo(op(train))


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for rows, vocab in ((32, 4096), (128, 32000), (64, 128256)):
        for name, mode, run in cases(rows, vocab):
            run()
            times = timeit.repeat(run, number=5, repeat=7)
            print(rows, vocab, name, mode, round(statistics.median(times) * 1e9 / 5), "ns/op")


if __name__ == "__main__":
    main()
