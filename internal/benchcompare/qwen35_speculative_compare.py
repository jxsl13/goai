"""Measure single-slot Qwen3.5 speculation across OpenAI-compatible servers."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

from serve_compare import events, host_info, launch, load_manifest

PROMPTS = {
    "code": "Implement a small TOML reader in idiomatic Go. Show a complete commented implementation "
            "with quoted strings, integer values, section names and line-numbered errors.",
    "debug": "Diagnose a Go service whose p99 latency rises under load while median latency stays flat. "
             "Give an ordered investigation with specific runtime metrics, trace evidence and follow-up experiments.",
    "prose": "Write an illustrated museum guide in ten paragraphs about the life cycle of a maple tree, "
             "from seed to sapling to mature tree. Use clear descriptions and concrete examples.",
    "structured": "Generate a JSON array with eight objects describing benchmark runs. Every object must have "
                  "a unique name, a count, a latency_ms value, and a description of its workload.",
    "translation": "Translate the following explanation into German, then summarize it in three paragraphs: "
                   + "Applications send small messages frequently while archival jobs stream large records. " * 14,
}


def encode(tokenizer, text):
    prompt = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def completion(url, engine, prompt, max_tokens, timeout, clock=time.monotonic):
    payload = engine.get("request_options", {}) | {
        "model": engine["model"], "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0, "top_p": 1, "cache_prompt": False,
        "stream": True, "stream_options": {"include_usage": True},
    }
    request = Request(url + "/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json", "Accept": "text/event-stream"})
    start = clock()
    first = last = usage = finish = None
    content = []
    timings = {}
    done = False
    with urlopen(request, timeout=timeout) as stream:
        for event in events(stream):
            if event == b"[DONE]":
                done = True
                break
            row = json.loads(event)
            if row.get("error"):
                raise RuntimeError(str(row["error"]))
            usage = row.get("usage") or usage
            timings.update(row.get("timings") or {})
            for choice in row.get("choices", []):
                finish = choice.get("finish_reason") or finish
                if text := choice.get("text"):
                    last = clock()
                    if first is None:
                        first = last
                    content.append(text)
    elapsed = clock() - start
    if not done or not usage or not finish or first is None:
        raise RuntimeError("incomplete completion stream or missing usage")
    count = usage["completion_tokens"]
    decode = (count - 1) / (last - first) if count > 1 and last > first else None
    return {
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": count, "finish": finish,
        "ttft_s": first - start, "e2e_s": elapsed, "decode_tok_s": decode,
        "end_to_end_tok_s": count / elapsed, "usage": usage, "timings": timings,
        "output_sha256": hashlib.sha256("".join(content).encode()).hexdigest(),
    }


def summarize(runs, reference):
    groups = {}
    for run in runs:
        groups.setdefault((run["engine"], run["prompt"]), []).append(run)
    estimates = {}
    for (engine, name), samples in groups.items():
        rates = [row["decode_tok_s"] for row in samples if row["decode_tok_s"] is not None]
        estimates.setdefault(engine, {})[name] = {
            "decode_tok_s": statistics.median(rates) if rates else None,
            "decode_samples": len(rates),
            "ttft_s": statistics.median(row["ttft_s"] for row in samples),
            "end_to_end_tok_s": statistics.median(row["end_to_end_tok_s"] for row in samples),
        }

    comparisons = {}
    for engine, prompts in estimates.items():
        if engine == reference:
            continue
        ratios = {}
        for name, result in prompts.items():
            baseline = estimates[reference][name]
            if result["decode_tok_s"] is not None and baseline["decode_tok_s"] is not None:
                ratios[name] = result["decode_tok_s"] / baseline["decode_tok_s"]
        comparisons[engine] = {
            "decode_ratio_by_prompt": ratios,
            "median_paired_decode_ratio": statistics.median(ratios.values()) if ratios else None,
        }
    return {"per_prompt": estimates, "relative_to_reference": comparisons}


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def compare(args, engines, tokenizer):
    prompts = {name: encode(tokenizer, text) for name, text in PROMPTS.items()}
    if max(map(len, prompts.values())) + args.max_tokens + 1 > args.context:
        raise ValueError("the context must fit each full prompt and its output budget")
    warmup = encode(tokenizer, "What is two plus two?")
    runs = []
    report = {
        "host": host_info(), "engines": engines, "reference": args.reference,
        "context": args.context, "output_budget": args.max_tokens, "repeats": args.repeats,
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "prompt_token_ids": prompts, "runs": runs,
    }
    for repeat in range(args.repeats):
        order = engines if repeat % 2 == 0 else reversed(engines)
        for engine in order:
            name = engine["name"]
            log = args.output.with_name(f"{args.output.stem}-{repeat + 1}-{name}.log")
            print(f"{repeat + 1}-{name}", flush=True)
            with launch(engine, 1, args.context, log, args.timeout) as (url, rss, argv):
                completion(url, engine, warmup, 8, args.timeout)
                for label, ids in prompts.items():
                    sample = completion(url, engine, ids, args.max_tokens, args.timeout)
                    runs.append(dict(engine=name, repeat=repeat + 1, prompt=label, command=argv,
                                     peak_rss_mib=rss.peak / 1024, log=log.name, **sample))
                    write_report(args.output, report)
    report["comparison"] = summarize(runs, args.reference)
    write_report(args.output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Qwen3.5 tokenizer.json")
    parser.add_argument("--reference", required=True, help="engine name used for paired speed ratios")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    engines = load_manifest(args.engines)
    if args.reference not in {engine["name"] for engine in engines} or len(engines) < 2:
        parser.error("provide a reference and at least one other engine")
    if min(args.context, args.max_tokens, args.repeats, args.timeout) < 1:
        parser.error("context, max-tokens, repeats and timeout must be positive")

    from tokenizers import Tokenizer
    compare(args, engines, Tokenizer.from_file(str(args.tokenizer)))


if __name__ == "__main__":
    main()
