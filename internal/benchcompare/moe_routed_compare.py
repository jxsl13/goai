"""Eager PyTorch CPU reference using BenchmarkRoutedMoE model exports."""

import argparse
from pathlib import Path
import statistics
import timeit

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def make_step(path):
    weights = load_file(path)
    routes = weights.pop("routes").long()
    k = routes.shape[1]
    experts = weights["b"].numel()
    for value in weights.values():
        value.requires_grad_()
    x = weights["x"]
    params = list(weights.values())

    def route():
        logits = torch.addmm(weights["b"], x, weights["w"])
        gates = logits.softmax(dim=1)
        selected, ids = gates.topk(k, dim=1)
        return selected / selected.sum(dim=1, keepdim=True), ids

    with torch.no_grad():
        if not torch.equal(routes.sort().values, route()[1].sort().values):
            raise ValueError(f"{path.name}: selected experts differ")

    def step():
        gate, ids = route()
        ids = ids.flatten()
        order = ids.argsort(stable=True)
        tokens = order // k
        counts = ids.bincount(minlength=experts).tolist()
        batches = x.index_select(0, tokens).split(counts)
        parts = []
        for i, batch in enumerate(batches):
            if counts[i]:
                hidden = F.silu(batch @ weights[f"gate{i}"]) * (batch @ weights[f"up{i}"])
                parts.append(hidden @ weights[f"down{i}"])
        scaled = torch.cat(parts) * gate.flatten().index_select(0, order)[:, None]
        out = torch.zeros_like(x).index_add_(0, tokens, scaled)
        return torch.autograd.grad(out, params, torch.ones_like(out), allow_unused=True)

    return step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads")
    for path in sorted(args.directory.glob("t*-d*-e*-k*.safetensors")):
        step = make_step(path)
        step()
        times = timeit.repeat(step, number=5, repeat=7)
        print(path.stem, round(statistics.median(times) * 1e9 / 5), "ns/step")


if __name__ == "__main__":
    main()
