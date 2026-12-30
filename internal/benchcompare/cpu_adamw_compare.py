"""Time a full PyTorch CPU AdamW step on BenchmarkCPUAdamWTraining exports."""

import argparse
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def measure(path, steps):
    weights = load_file(path)
    for w in weights.values():
        w.requires_grad_()
    opt = torch.optim.AdamW(weights.values(), lr=1e-3, weight_decay=0.1, fused=True)
    seq, dim = weights["pos_emb"].shape
    ids = torch.arange(seq)
    depth = sum(name.endswith("attn.wq") for name in weights)

    def norm(x, prefix):
        return F.layer_norm(
            x, (dim,), weights[prefix + ".gamma"], weights[prefix + ".beta"], 1e-5
        )

    def step():
        opt.zero_grad(set_to_none=True)
        x = F.embedding(ids, weights["tok_emb"]) + F.embedding(ids, weights["pos_emb"])
        for layer in range(depth):
            p = f"blocks.{layer}."
            h = norm(x, p + "ln1")
            q, k, v = [
                (h @ weights[p + "attn.w" + key]).view(1, seq, dim // 64, 64).transpose(1, 2)
                for key in "qkv"
            ]
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + attn.transpose(1, 2).reshape(seq, dim) @ weights[p + "attn.wo"]
            h = norm(x, p + "ln2")
            h = F.gelu(torch.addmm(weights[p + "ffn.b1"], h, weights[p + "ffn.w1"]))
            x = x + torch.addmm(weights[p + "ffn.b2"], h, weights[p + "ffn.w2"])
        loss = F.cross_entropy(norm(x, "lnf") @ weights["head"], ids)
        loss.backward()
        opt.step()
        return loss.item()

    first = step()
    start = time.perf_counter_ns()
    for _ in range(steps):
        step()
    return first, (time.perf_counter_ns() - start) / steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for path in sorted(args.directory.glob("*.safetensors")):
        results = [measure(path, args.steps) for _ in range(args.rounds)]
        print(path.stem, results[0][0], "first loss", statistics.median(x[1] for x in results), "ns/step")


if __name__ == "__main__":
    main()
