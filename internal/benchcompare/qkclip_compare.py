"""Eager PyTorch CPU reference for QK-Clip probes and weight correction."""

import math
import statistics
import timeit

import torch

CASES = (
    (64, 64, 4, 64, True),
    (256, 256, 8, 64, True),
    (512, 512, 8, 64, False),
    (1024, 1024, 8, 128, True),
    (259, 413, 8, 64, True),
    (128, 256, 4, 37, False),
)


def probe(sq, sk, heads, width, causal, dtype=torch.float32):
    def matrix(rows, factor, shift, modulus):
        indices = torch.arange(rows * heads * width).view(rows, heads, width)
        return (((indices * factor + shift) % modulus - modulus // 2).float() / 64).to(dtype)

    q = matrix(sq, 37, 3, 251).transpose(0, 1)
    k = matrix(sk, 53, 7, 239).permute(1, 2, 0)
    mask = torch.ones((sq, sk), dtype=torch.bool).triu_(1) if causal else None
    scale = 1 / math.sqrt(width)

    def run():
        scores = torch.bmm(q.float(), k.float())
        if mask is not None:
            scores.masked_fill_(mask, -math.inf)
        return scores.amax(dim=(1, 2)).double().mul_(scale)

    return run


def clip(dtype):
    weights = (torch.ones(2048, 2048, dtype=dtype), -torch.ones(2048, 2048, dtype=dtype))
    peaks = [256 if h % 4 == 0 else 0 for h in range(16)]

    def run():
        for h, peak in enumerate(peaks):
            if peak > 225:
                gamma = math.sqrt(225 / peak)
                for w in weights:
                    w[:, h * 128 : (h + 1) * 128].mul_(gamma)

    return run


def cases():
    for q, k, h, d, causal in CASES:
        yield f"q{q}-k{k}-h{h}-d{d}-c{str(causal).lower()}", probe(q, k, h, d, causal)
    for name, dt in (("f32", torch.float32), ("f64", torch.float64),
                     ("f16", torch.float16), ("bf16", torch.bfloat16)):
        yield "clip-" + name, clip(dt)
        if dt in (torch.float16, torch.bfloat16):
            yield "probe-" + name, probe(512, 512, 8, 64, True, dt)


def main():
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    samples = {}
    for _ in range(7):
        for name, run in cases():
            if not name.startswith("clip-"):
                run()
            samples.setdefault(name, []).append(timeit.timeit(run, number=8) * 1e9 / 8)
    for name, times in samples.items():
        print(name, round(statistics.median(times)), "ns/op")


if __name__ == "__main__":
    main()
