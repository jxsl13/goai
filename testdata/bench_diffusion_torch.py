#!/usr/bin/env python3
"""Compare warm CPU masked-diffusion generation with identical float64 weights.

Build the Go test binary with go test -c -o /tmp/nlp.test ./nlp and pass its
path to this script. GOMAXPROCS sets the Go worker and PyTorch thread counts.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def generate(w, vocab, normalization):
    length, dim, heads = 32, 32, 4
    ids = torch.full((length,), vocab, dtype=torch.long)
    scratch = torch.empty((length, vocab + 1), dtype=w["head"].dtype)
    for step in range(8):
        x = w["tok_emb"][ids] + w["pos_emb"]
        h = F.layer_norm(x, (dim,), w["blocks.0.ln1.gamma"], w["blocks.0.ln1.beta"])
        qkv = (h @ w["qkv"]).view(length, 3, heads, dim // heads)
        q, k, v = qkv.permute(1, 2, 0, 3).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(length, dim)
        x = x + attn @ w["blocks.0.attn.wo"]
        h = F.layer_norm(x, (dim,), w["blocks.0.ln2.gamma"], w["blocks.0.ln2.beta"])
        x = x + (F.gelu(h @ w["blocks.0.ffn.w1"] + w["blocks.0.ffn.b1"]) @ w["blocks.0.ffn.w2"] + w["blocks.0.ffn.b2"])
        x = F.layer_norm(x, (dim,), w["lnf.gamma"], w["lnf.beta"])
        masked = (ids == vocab).nonzero().flatten()
        hidden = x if step == 0 else x[masked]
        projected = scratch[:hidden.shape[0]]
        torch.mm(hidden, w["head"], out=projected)
        rows = projected[:, :vocab]
        values, tokens = rows.max(dim=1)
        ids[masked] = tokens
        remain = length - (step + 1) * (length // 8)
        if remain:
            if normalization == "softmax":
                confidence = rows.softmax(dim=1).gather(1, tokens[:, None]).flatten()
            else:
                confidence = (values - rows.logsumexp(dim=1)).exp()
            ids[masked[confidence.argsort(stable=True)[:remain]]] = vocab
    return ids.tolist()


def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    procs = int(os.environ.get("GOMAXPROCS", torch.get_num_threads()))
    env = {**os.environ, "GOMAXPROCS": str(procs)}
    torch.set_num_threads(procs)
    print("PyTorch", torch.__version__, "Go/PyTorch threads", procs, flush=True)
    with tempfile.TemporaryDirectory() as path:
        subprocess.run([binary, "-test.run=^TestExportDiffusionBenchFixture$"],
                       env={**env, "GOAI_DIFFUSION_BENCH_DIR": path}, check=True)
        for vocab in (4096, 32768):
            with np.load(Path(path) / f"{vocab}.npz") as arrays:
                weights = {k: torch.from_numpy(arrays[k]) for k in arrays}
            expected = json.loads((Path(path) / f"{vocab}.json").read_text())
            weights["qkv"] = torch.cat([weights[f"blocks.0.attn.w{v}"] for v in "qkv"], dim=1)
            for mode in ("softmax", "logsumexp"):
                if generate(weights, vocab, mode) != expected:
                    raise ValueError(f"generated tokens differ for vocabulary {vocab} with {mode}")
            repeats = 10

            def torch_ns(mode):
                start = time.perf_counter_ns()
                for _ in range(repeats):
                    generate(weights, vocab, mode)
                return (time.perf_counter_ns() - start) / repeats

            def go_ns():
                out = subprocess.check_output(
                    [binary, "-test.run=^$", f"-test.bench=^BenchmarkDiffusionGenerate$/^{vocab}$",
                     f"-test.benchtime={repeats}x"], env=env, text=True)
                m = re.search(rf"^BenchmarkDiffusionGenerate/{vocab}(?:-\d+)?\s+{repeats}\s+([\d.]+) ns/op", out, re.M)
                if m is None:
                    raise ValueError(out)
                return float(m[1])

            go_ns()
            arms = [("GoAI", go_ns), ("PyTorch-softmax", lambda: torch_ns("softmax")),
                    ("PyTorch-logsumexp", lambda: torch_ns("logsumexp"))]
            samples = {name: [] for name, _ in arms}
            for _ in range(6):
                for name, measure in arms:
                    samples[name].append(measure())
                arms = arms[1:] + arms[:1]
            for name, ns in samples.items():
                print(vocab, name, "median ms", round(statistics.median(ns) / 1e6, 3),
                      "samples ms", [round(v / 1e6, 3) for v in ns], flush=True)


if __name__ == "__main__":
    main()
