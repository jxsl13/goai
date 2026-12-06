"""Compare complete float32 SmolLM2 CPU prompt forwards, including every vocabulary logit."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


def torch_worker(model_dir, inputs, workers, samples, dest):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(workers)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True,
    ).eval()
    with torch.inference_mode(), (dest / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("case", "sample", "ns"))
        for case, ids in enumerate(json.loads(inputs.read_text())):
            tokens = torch.tensor([ids], dtype=torch.long)
            for rep in range(samples + 1):
                start = time.perf_counter_ns()
                logits = model(input_ids=tokens, use_cache=False).logits
                ns = time.perf_counter_ns() - start
                if rep:
                    writer.writerow((case, rep, ns))
                else:
                    logits.numpy().astype("<f4", copy=False).tofile(dest / f"case-{case}.f32")


def layout_orders():
    # Two Williams squares balance launch positions and adjacent engine pairs.
    labels = ("legacy", "dense", "checkpoint", "pytorch")
    for square in (labels, (labels[0], labels[2], labels[1], labels[3])):
        for i in range(4):
            yield tuple(square[(i + j) % 4] for j in (0, 1, 3, 2))


def cpp_orders(go_engines):
    engines = (*go_engines, "pytorch", "llamacpp-auto", "llamacpp-off")
    for direction in (engines, engines[::-1]):
        for i in range(len(engines)):
            yield direction[i:] + direction[:i]


def compare(args):
    with tempfile.TemporaryDirectory() as tmp, args.output.open("w", newline="") as stream:
        td = Path(tmp)
        prompt = json.loads(args.prompts.read_text())
        if args.lengths:
            cases = [(i, n) for i in range(len(prompt)) for n in args.lengths]
        else:
            cases = [(0, n) for n in (32, 128, 256, 512)] + [(i, 128) for i in range(1, len(prompt))]
        inputs = [(prompt[i]["ids"] * n)[:n] for i, n in cases]
        inputs_file = td / "inputs.json"
        inputs_file.write_text(json.dumps(inputs))
        vocab = json.loads((args.model_dir / "config.json").read_text())["vocab_size"]
        env = dict(os.environ, GOMAXPROCS=str(args.workers), VECLIB_MAXIMUM_THREADS=str(args.workers),
                   OMP_NUM_THREADS=str(args.workers), OPENBLAS_NUM_THREADS=str(args.workers))
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("campaign", "workers", "prompt", "length", "engine", "sample", "ns",
                         "minimum_cosine", "top_tokens_matched", "max_abs_error", "tokens_sha256", "go_blas_threads",
                         "quality_pass"))
        compare_weights = args.compare_layouts or args.previous is not None
        if args.previous:
            go_engines = ("previous", "current")
            orders = itertools.permutations((*go_engines, "pytorch"))
        elif args.compare_layouts:
            go_engines = ("legacy", "dense", "checkpoint")
            orders = layout_orders()
        else:
            go_engines = ("cpu", "blas")
            orders = itertools.permutations((*go_engines, "pytorch"))
        reference_engine = go_engines[0]
        if args.cpp:
            orders = cpp_orders(go_engines)
        loads = []
        parameter_hash = None
        for campaign, order in enumerate(orders, 1):
            observations = {}
            for engine in order:
                worker_env = {**env, "GOAI_BENCH_MATMUL": args.matmul}
                dest = td / engine
                dest.mkdir(exist_ok=True)
                if engine == "pytorch":
                    cmd = [sys.executable, __file__, "--torch-worker", "--model-dir", args.model_dir,
                           "--inputs", inputs_file, "--workers", str(args.workers),
                           "--samples", str(args.samples), "--output", dest]
                elif engine.startswith("llamacpp-"):
                    mode = engine.removeprefix("llamacpp-")
                    cmd = [args.cpp, args.libdir, args.gguf, inputs_file, dest, mode, str(args.workers), str(args.samples)]
                else:
                    attention = args.attention if compare_weights else engine
                    worker = args.previous if engine == "previous" else args.go
                    cmd = [worker, args.model_dir, inputs_file, attention, str(args.samples), dest]
                    if compare_weights:
                        cmd.append(engine if args.compare_layouts else "checkpoint")
                    if args.blas_threads:
                        worker_env = {**worker_env, "VECLIB_MAXIMUM_THREADS": str(args.blas_threads),
                                      "OPENBLAS_NUM_THREADS": str(args.blas_threads)}
                if engine.startswith("llamacpp-"):
                    log_path = args.output.with_suffix(f".{engine}.log")
                    with log_path.open("w" if campaign == 1 else "a") as log:
                        print(f"campaign {campaign}", file=log, flush=True)
                        subprocess.run(cmd, env=worker_env, stdout=log, stderr=subprocess.STDOUT, check=True)
                else:
                    subprocess.run(cmd, env=worker_env, check=True)
                if compare_weights and engine in go_engines:
                    with (dest / "load.csv").open() as f:
                        record, = csv.DictReader(f)
                    digest = record["parameter_sha256"]
                    if len(digest) != 64 or parameter_hash not in (None, digest):
                        raise ValueError(f"{engine} changed prepared weights in campaign {campaign}")
                    parameter_hash = digest
                    loads.append({"campaign": campaign, "engine": engine, **record})
                with (dest / "samples.csv").open() as f:
                    observations[engine] = list(csv.DictReader(f))
            for case, (prompt_id, length) in enumerate(cases):
                reference = np.fromfile(td / reference_engine / f"case-{case}.f32", "<f4").reshape(length, vocab)
                token_hash = hashlib.sha256(np.asarray(inputs[case], dtype="<i4").tobytes()).hexdigest()
                for engine in order:
                    other = np.fromfile(td / engine / f"case-{case}.f32", "<f4").reshape(length, vocab)
                    if engine == "dense" and not np.array_equal(reference.view("<u4"), other.view("<u4")):
                        raise ValueError(f"direct float32 loading changed dense logits for case {case}")
                    cosine, hits, error = 1.0, 0, 0.0
                    for a, b in zip(reference, other):
                        a, b = a.astype(np.float64), b.astype(np.float64)
                        value = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                        if not np.isfinite(value):
                            raise ValueError(f"{engine} returned nonfinite logits for case {case}")
                        cosine = min(cosine, value)
                        hits += int(np.argmax(a) == np.argmax(b))
                        error = max(error, float(np.max(np.abs(a - b))))
                    quality_pass = cosine >= 0.9995 and hits >= 0.97 * length
                    if not quality_pass:
                        message = f"{engine} disagrees with ordinary Go on case {case}: {cosine}, {hits}"
                        if engine != "current" and not engine.startswith("llamacpp-"):
                            raise ValueError(message)
                        print(message, flush=True)
                    obs = [row for row in observations[engine] if int(row["case"]) == case]
                    if [int(v["sample"]) for v in obs] != list(range(1, args.samples + 1)) or any(int(v["ns"]) <= 0 for v in obs):
                        raise ValueError(f"incomplete {engine} timings for case {case}")
                    for row in obs:
                        writer.writerow((campaign, args.workers, prompt_id, length, engine, row["sample"],
                                         row["ns"], cosine, hits, error, token_hash,
                                         (args.blas_threads or args.workers) if engine in go_engines else "",
                                         int(quality_pass)))
            stream.flush()
            print(f"campaign {campaign} passed", flush=True)

        if loads:
            with args.output.with_suffix(".load.csv").open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=loads[0], lineterminator="\n")
                out.writeheader()
                out.writerows(loads)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--blas-threads", type=int, help="cap native threads for the Go engines")
    p.add_argument("--go", type=Path)
    p.add_argument("--cpp", type=Path, help="compiled llama.cpp CPU prompt worker")
    p.add_argument("--libdir", type=Path, help="directory containing the llama.cpp release libraries")
    p.add_argument("--gguf", type=Path, help="float32 GGUF verified against the Hugging Face checkpoint")
    p.add_argument("--matmul", choices=("cpu", "blas"), default="blas", help="matrix product provider for the Go engines")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--compare-layouts", action="store_true", help="compare three Go checkpoint loaders with PyTorch")
    comparison.add_argument("--previous", type=Path, help="compare two Go revisions using the checkpoint layout")
    p.add_argument("--attention", choices=("cpu", "blas"), default="blas", help="attention provider for the layout or revision comparison")
    p.add_argument("--lengths", type=int, nargs="+", help="run these prompt lengths for every input")
    p.add_argument("--torch-worker", action="store_true")
    p.add_argument("--inputs", type=Path)
    p.add_argument("--prompts", type=Path, default=Path(__file__).parents[1] / "smollm2_dense_prompts.json")
    args = p.parse_args()
    if min(args.workers, args.samples) < 1:
        p.error("worker and sample counts must be positive")
    if args.blas_threads is not None and not 1 <= args.blas_threads <= args.workers:
        p.error("the native thread cap must be within the worker budget")
    if args.lengths and (min(args.lengths) < 1 or len(args.lengths) != len(set(args.lengths))):
        p.error("prompt lengths must be positive and distinct")
    if any((args.cpp, args.libdir, args.gguf)):
        if not all((args.cpp, args.libdir, args.gguf)):
            p.error("provide --cpp, --libdir and --gguf together")
        args.cpp = args.cpp.resolve(strict=True)
        args.libdir = args.libdir.resolve(strict=True)
        args.gguf = args.gguf.resolve(strict=True)
    if args.torch_worker:
        if not args.inputs:
            p.error("provide the token inputs")
        torch_worker(args.model_dir, args.inputs, args.workers, args.samples, args.output)
    else:
        if not args.go:
            p.error("provide the compiled Go worker")
        args.go = args.go.resolve(strict=True)
        if args.previous:
            args.previous = args.previous.resolve(strict=True)
        compare(args)
