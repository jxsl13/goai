"""Compare cold text prefill on oMLX, GoAI and llama.cpp on one Mac."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import signal
import struct
import subprocess
import time

from frontier_matrix import command, measure_completion, post, probe
from serve_compare import host_info, interrupt, launch, write_atomic
from serve_workload import CONTEXT_TEXT


ORDER = ("omlx", "goai", "llama.cpp", "llama.cpp", "goai", "omlx")


def gpu_samples(_timeout):
    samples = []
    for _ in range(3):
        time.sleep(1)
        data = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True)
        match = re.search(r'"Device Utilization %"\s*=\s*(\d+)', data)
        if not match:
            raise RuntimeError("no Apple GPU utilization counter")
        samples.append(int(match[1]))
    return samples


def gguf_ids(args, text):
    tokenizer = args.llama.with_name("llama-tokenize")
    cmd = [tokenizer, "-m", args.gguf, "--ids", "--no-escape", "--no-parse-special", "--offline", "-p", text]
    return json.loads(subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL))


def verified_input(url, text, ids, native_model, timeout):
    if native_model:
        body = dict(model=native_model, prompt=text, add_special_tokens=True)
        with post(url.removesuffix("/v1") + "/tokenize", body, timeout) as response:
            if json.load(response)["tokens"] != ids:
                raise ValueError("the MLX and GGUF tokenizers disagree on this input")
    return text, ids


def send_completion(url, row, output, timeout, *, native_model):
    text, ids = row
    body = dict(max_tokens=output, temperature=0, top_p=1, ignore_eos=True,
                stream=True, stream_options={"include_usage": True})
    headers = None
    if native_model:
        body.update(model=native_model, prompt=text, repetition_penalty=1)
        headers = {"X-oMLX-Cache": "off", "X-oMLX-Cache-Store": "off"}
    else:
        body.update(model="matrix", prompt=ids, cache_prompt=False, repeat_penalty=1)
    result = measure_completion(url, body, len(ids), timeout, headers)
    if (result["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") != 0:
        raise ValueError("expected an explicit zero cached-token count")
    result["input_sha256"] = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
    return result


def server_command(args, engine, width):
    peer = engine == "llama.cpp"
    model = args.mlx_model if engine == "goai-mlx" else args.gguf
    cmd = command(args.llama if peer else args.goai, model, peer)
    # With one slot the total context already specifies the entire slot.
    # Older llama-server releases do not recognize the per-slot flag.
    if peer and width == 1 and "--kv-unified-per-slot" in cmd:
        index = cmd.index("--kv-unified-per-slot")
        del cmd[index:index + 2]
    return cmd


def native_command(args, tag):
    cmd = [str(args.omlx), "serve", "--headless", "--model-dir", str(args.mlx_model.parent),
           "--base-path", str(args.dir / ("state-" + tag)), "--host", "{host}", "--port", "{port}",
           "--no-cache", "--max-concurrent-requests", "{concurrency}"]
    if args.omlx_memory_guard_gb is not None:
        cmd.extend(["--memory-guard-gb", str(args.omlx_memory_guard_gb)])
    return cmd


def run(args):
    prompts = {}
    warm = "One useful characteristic of an apple is"
    tokens = {warm: gguf_ids(args, warm)}
    for width in args.streams:
        for count in args.blocks:
            texts = [f"Branch {j}. " + CONTEXT_TEXT * count + "\nContinue the report with concrete examples."
                     for j in range(width)]
            for text in texts:
                if text not in tokens:
                    tokens[text] = gguf_ids(args, text)
                if len(tokens[text]) + args.output > args.context:
                    raise ValueError("the prompt and output exceed the requested context")
            prompts[width, count] = texts

    report = dict(host=host_info(), native_model=str(args.mlx_model), gguf=str(args.gguf),
                  versions={}, sha256={}, output=args.output, runs=[])
    shards = sorted(args.mlx_model.glob("*.safetensors"))
    if not shards or any(args.mlx_model.glob("*.gguf")):
        raise ValueError("expected a native MLX checkpoint directory")
    for path in [args.gguf, args.mlx_model / "config.json", args.mlx_model / "tokenizer.json", *shards]:
        with path.open("rb") as f:
            report["sha256"][str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    for engine, binary in (("goai", args.goai), ("llama.cpp", args.llama), ("omlx", args.omlx)):
        report["versions"][engine] = subprocess.check_output(
            [binary, "--version"], text=True, stderr=subprocess.STDOUT).strip()

    order = ORDER
    if args.mlx_only:
        order = ("goai-mlx", "omlx", "omlx", "goai-mlx")
    elif args.include_goai_mlx:
        first = ("omlx", "goai", "goai-mlx", "llama.cpp")
        order = first + first[::-1]
    for width in args.streams:
        for index, engine in enumerate(order):
            native = engine == "omlx"
            tag = f"{width}-{index}"
            if native:
                cmd = native_command(args, tag)
            else:
                cmd = server_command(args, engine, width)
            spec = dict(command=cmd, env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
            with launch(spec, width, args.context, args.dir / (tag + ".log"), args.timeout) as (url, rss, argv):
                def checked_row(text):
                    return verified_input(url, text, tokens[text], args.mlx_model.name if native else None, args.timeout)

                send = partial(send_completion, native_model=args.mlx_model.name if native else None)
                send(url, checked_row(warm), args.warmup_output or args.output, args.timeout)
                cases = []
                for count in args.blocks:
                    rows = [checked_row(text) for text in prompts[width, count]]
                    result = probe(url, rows, args.output, args.timeout, send_completion=send, sample_gpu=gpu_samples)
                    cases.append(dict(blocks=count, **result))
                    print(engine, width, len(rows[0][1]), f'{result["elapsed"]:.3f}s', flush=True)
                report["runs"].append(dict(engine=engine, streams=width, argv=argv, peak_kib=rss.peak, cases=cases))
                write_atomic(args.dir / "results.json", json.dumps(report) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("goai", "llama", "omlx", "gguf", "mlx-model", "dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    engines = parser.add_mutually_exclusive_group()
    engines.add_argument("--mlx-only", action="store_true",
                         help="compare only oMLX and GoAI on the native weights, using the GGUF for tokenization")
    engines.add_argument("--include-goai-mlx", action="store_true",
                         help="also load the same native MLX checkpoint in gollama")
    parser.add_argument("--omlx-memory-guard-gb", type=int, help="override oMLX's process memory ceiling in GiB")
    parser.add_argument("--warmup-output", type=int, help="warmup tokens (defaults to --output)")
    parser.add_argument("--streams", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--blocks", nargs="+", type=int, default=[8, 40])
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--output", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if args.omlx_memory_guard_gb is not None and args.omlx_memory_guard_gb < 1:
        parser.error("positive memory guard required")
    if args.warmup_output is not None and args.warmup_output < 2:
        parser.error("at least two warmup tokens required")
    if min(args.streams + args.blocks + [args.context, args.timeout]) < 1 or args.output < 2:
        parser.error("positive dimensions and at least two generated tokens required")
    for field in ("goai", "llama", "omlx", "gguf", "mlx_model"):
        setattr(args, field, getattr(args, field).resolve(strict=True))
    args.dir = args.dir.resolve()
    args.dir.mkdir()
    run(args)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    main()
