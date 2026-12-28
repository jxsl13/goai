"""Replay exported GoAI report logits with an installed MLX-LM on the same weights."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(actual, reference):
    """Measure one vocabulary row in float64 without centering its logits."""
    a, b = (np.asarray(row, dtype=np.float64) for row in (actual, reference))
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("expected two equal, nonempty vocabulary rows")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite logit")

    def probabilities(row):
        weights = np.exp(row - row.max())
        return weights / weights.sum()

    norm = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = float((a * b).sum() / norm) if norm else float(np.array_equal(a, b))
    tv = float(np.abs(probabilities(a) - probabilities(b)).sum() / 2)
    return dict(goai=int(a.argmax()), reference=int(b.argmax()), cosine=cosine, tv=tv)


def replay(model, path, chunk, half_kv):
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    class RoundedKVCache(KVCache):
        def update_and_fetch(self, keys, values):
            # Isolate storage rounding. Attention still runs in FP32.
            def rounded(x):
                return x.astype(mx.float16).astype(mx.float32)

            return super().update_and_fetch(rounded(keys), rounded(values))

    data = json.loads((path / "inputs.json").read_text())
    prompt, history, vocab = data["prompt"], data["history"], data["vocab"]
    if not prompt or not history or not all(type(i) is int and 0 <= i < vocab for i in prompt + history):
        raise ValueError(f"{path}: invalid token sequence")
    logits = path / "logits.f32"
    if logits.stat().st_size != len(history) * vocab * 4:
        raise ValueError(f"{path}: unexpected logit file size")
    actual = np.memmap(logits, dtype="<f4", mode="r", shape=(len(history), vocab))

    cache = make_prompt_cache(model)
    if half_kv:
        if not any(type(c) is KVCache for c in cache):
            raise ValueError("no standard attention cache to round")
        cache = [RoundedKVCache() if type(c) is KVCache else c for c in cache]

    widths = []
    if chunk:
        for start in range(0, len(prompt) - 1, chunk):
            end = min(start + chunk, len(prompt) - 1)
            model(mx.array([prompt[start:end]]), cache=cache)
            mx.eval([c.state for c in cache])
            widths.append(end - start)
        prompt = prompt[-1:]
    widths.append(len(prompt))

    rows = []
    for position, token in enumerate(history, 1):
        output = model(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32)
        metrics = compare(actual[position - 1], np.array(output))
        rows.append(dict(position=position, **metrics))
        prompt = [token]

    return dict(
        report=path.name, prompt_chunks=widths, half_kv=half_kv, rows=rows,
        history_misses=[r["position"] for r, token in zip(rows, history) if r["goai"] != token],
        winner_misses=[r["position"] for r in rows if r["goai"] != r["reference"]],
        distribution_misses=[r["position"] for r in rows if r["cosine"] < 0.995 or r["tv"] > 0.10],
        min_cosine=min(r["cosine"] for r in rows), max_tv=max(r["tv"] for r in rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--chunk", type=int, default=0,
                        help="prefill width before the last prompt token (default: one full prompt)")
    parser.add_argument("--half-kv", action="store_true", help="round attention keys and values to FP16")
    args = parser.parse_args()
    if args.chunk < 0 or not args.model.is_dir():
        parser.error("provide a local model directory and a nonnegative chunk size")

    import mlx.core as mx
    from mlx_lm import load

    mx.set_cache_limit(128 << 20)
    model, _ = load(str(args.model.resolve()), lazy=True)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    results = [replay(model, path, args.chunk, args.half_kv) for path in args.reports]
    print(json.dumps(results, indent=2, allow_nan=False))
    return int(any(r["history_misses"] or r["winner_misses"] or r["distribution_misses"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
