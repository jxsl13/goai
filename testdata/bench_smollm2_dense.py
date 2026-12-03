"""Float32 last-row inference on the checkpoint used by TestDenseLlamaCheckpoint."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


class MLXRunner:
    def __init__(self, directory):
        import mlx.core as mx
        from mlx_lm.models.llama import Model, ModelArgs

        self.mx = mx
        args = ModelArgs.from_dict(json.loads((directory / "config.json").read_text()))
        self.model = Model(args)
        weights = self.model.sanitize(mx.load(str(directory / "model.safetensors")))
        self.model.load_weights(list(weights.items()))
        self.model.set_dtype(mx.float32)
        self.model.eval()
        mx.eval(self.model.parameters())
        assert self.model.model.embed_tokens.weight.dtype == mx.float32
        self.tied = args.tie_word_embeddings

    def cache(self, length):
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def reset(self, cache):
        from mlx_lm.models.cache import trim_prompt_cache
        trim_prompt_cache(cache, cache[0].size())
        self.mx.synchronize()
        return cache

    def ids(self, tokens):
        return self.mx.array([tokens], dtype=self.mx.int32)

    def forward(self, tokens, cache):
        hidden = self.model.model(tokens, cache=cache)[:, -1:, :]
        logits = self.model.model.embed_tokens.as_linear(hidden) if self.tied else self.model.lm_head(hidden)
        self.mx.eval(logits)
        return logits

    def vector(self, logits):
        return np.asarray(logits, dtype="<f4").reshape(-1)


class TorchRunner:
    def __init__(self, directory, static):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.static = static
        torch.set_grad_enabled(False)
        torch.set_float32_matmul_precision("highest")
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        ).eval().to("mps")
        assert next(self.model.parameters()).dtype == torch.float32

    def cache(self, length):
        from transformers import DynamicCache, StaticCache
        if self.static:
            return StaticCache(config=self.model.config, max_cache_len=length)
        return DynamicCache(config=self.model.config)

    def reset(self, cache):
        if self.static:
            cache.reset()
            self.torch.mps.synchronize()
            return cache
        return self.cache(0)

    def ids(self, tokens):
        return self.torch.tensor([tokens], device="mps", dtype=self.torch.long)

    def forward(self, tokens, cache):
        logits = self.model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
        self.torch.mps.synchronize()
        return logits

    def vector(self, logits):
        return logits.cpu().numpy().reshape(-1)


def measure(runner, prompts, out, cached_appends):
    out.mkdir(parents=True, exist_ok=True)
    prompts_only = [(n, 0) for n in (1, 8, 17, 32, 64, 128)]
    appends = [(17, 32), (32, 64), (64, 128)] if cached_appends else []
    with (out / "logits.f32").open("wb") as raw, (out / "traces.csv").open("w", newline="") as trace:
        writer = csv.writer(trace, lineterminator="\n")
        writer.writerow(["prompt", "prompt_tokens", "greedy_ids", "prefix_tokens"])
        for i, prompt in enumerate(prompts):
            seq = (prompt["ids"] * 256)[:256]
            for n, pos in prompts_only + appends:
                cache = runner.cache(pos + n + 16)
                if pos:
                    runner.forward(runner.ids(seq[:pos]), cache)
                logits = runner.vector(runner.forward(runner.ids(seq[pos:pos+n]), cache))
                assert np.isfinite(logits).all()
                logits.tofile(raw)
                ids = []
                for j in range(16):
                    ids.append(int(np.argmax(logits)))
                    if j < 15:
                        logits = runner.vector(runner.forward(runner.ids([ids[-1]]), cache))
                writer.writerow([i, n, " ".join(map(str, ids)), pos])

    seq = (prompts[0]["ids"] * 256)[:256]
    with (out / "samples.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["workload", "sample", "ns_per_forward"])
        for n, pos in prompts_only + [(0, 0)] + appends:
            name = f"pp{n}" if n else "tg32"
            if pos:
                name += f"_ctx{pos}"
            prefix = runner.ids(seq[:pos]) if pos else None
            batches = [runner.ids(seq[pos:pos+n])] if n else [runner.ids([token]) for token in seq[:32]]
            cache = runner.cache((pos + n) or 32)

            def run():
                for batch in batches:
                    runner.forward(batch, cache)

            warm = time.perf_counter()
            repeats = 0
            while repeats < 2 or time.perf_counter() - warm < 0.075:
                if repeats:
                    cache = runner.reset(cache)
                if pos:
                    runner.forward(prefix, cache)
                run()
                repeats += 1
            for sample in range(1, 8):
                cache = runner.reset(cache)
                if pos:
                    runner.forward(prefix, cache)
                start = time.perf_counter_ns()
                run()
                writer.writerow([name, sample, time.perf_counter_ns() - start])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["mlx", "torch-static", "torch-dynamic"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("smollm2_dense_prompts.json"))
    parser.add_argument("--cached-appends", action="store_true")
    args = parser.parse_args()
    runner = MLXRunner(args.model) if args.engine == "mlx" else TorchRunner(args.model, args.engine == "torch-static")
    measure(runner, json.loads(args.prompts.read_text()), args.output, args.cached_appends)
