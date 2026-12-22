"""Paired cold-prompt Metal serving measurements for shared GGUF checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import signal
import statistics
import subprocess
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from serve_compare import events, host_info, interrupt, launch, write_atomic
from serve_workload import CONTEXT_TEXT

ORDER = ("goai", "llama.cpp", "llama.cpp", "goai")


def quiet_gpu(timeout):
    deadline = time.monotonic() + timeout
    samples = []
    while time.monotonic() < deadline:
        info = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True)
        match = re.search(r'"Device Utilization %"\s*=\s*(\d+)', info)
        if not match:
            raise RuntimeError("no Apple GPU utilization counter")
        samples.append(int(match[1]))
        if len(samples) >= 3 and max(samples[-3:]) < 5:
            return samples[-3:]
        time.sleep(1)
    raise RuntimeError("GPU did not become idle")


def post(url, body, timeout, headers=None):
    return urlopen(Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})}),
                   timeout=timeout)


def histories(url, length, width, timeout):
    # Tokenize once per case. Replay identical IDs even if tokenizers differ.
    rows = []
    for i in range(width):
        prefix = f"Report {length}, route {width}, branch {i}. "
        text = prefix + CONTEXT_TEXT * (1 + length // 32)
        with post(url.removesuffix("/v1") + "/tokenize",
                  dict(content=text, add_special=True, parse_special=False), timeout) as response:
            ids = json.load(response)["tokens"]
        if len(ids) < length:
            raise ValueError("tokenized prompt too short")
        rows.append(ids[:length])
    return rows


def completion(url, ids, output, timeout):
    body = dict(model="matrix", prompt=ids, max_tokens=output, temperature=0, ignore_eos=True,
                stream=True, cache_prompt=False, stream_options={"include_usage": True})
    return measure_completion(url, body, len(ids), timeout)


def measure_completion(url, body, prompt_tokens, timeout, headers=None):
    output = body["max_tokens"]
    usage = None
    stamps = []
    digest = hashlib.sha256()
    start = time.monotonic()
    with post(url + "/completions", body, timeout, headers=headers) as response:
        for event in events(response):
            if event == b"[DONE]":
                break
            message = json.loads(event)
            if "error" in message:
                raise RuntimeError(message["error"])
            if message.get("usage"):
                usage = message["usage"]
            for choice in message.get("choices", []):
                if choice.get("text"):
                    stamps.append(time.monotonic() - start)
                    digest.update(choice["text"].encode())
    if (not usage or usage["prompt_tokens"] != prompt_tokens or usage["completion_tokens"] != output
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or len(stamps) < 2 or stamps[-1] <= stamps[0]):
        raise ValueError(f"unusable stream with {len(stamps)} content chunks and usage {usage}")
    return dict(times=stamps, usage=usage, text_sha256=digest.hexdigest(),
                prefill=prompt_tokens / stamps[0], decode=(output - 1) / (stamps[-1] - stamps[0]))


def probe(url, rows, output, timeout, *, send_completion=completion, sample_gpu=quiet_gpu):
    gpu = sample_gpu(timeout)
    gate = threading.Barrier(len(rows) + 1, timeout=timeout)

    def send(row):
        gate.wait()
        return send_completion(url, row, output, timeout)

    with ThreadPoolExecutor(len(rows)) as pool:
        futures = [pool.submit(send, row) for row in rows]
        start = time.monotonic()
        gate.wait()
        samples = [f.result() for f in futures]
        elapsed = time.monotonic() - start
    return dict(gpu_percent=gpu, requests=samples, elapsed=elapsed,
                aggregate=output * len(rows) / elapsed,
                **{key: statistics.median(s[key] for s in samples) for key in ("prefill", "decode")})


def command(binary, model, peer, prefill_rows=None):
    cmd = [str(binary), "-m", str(model), "--host", "{host}", "--port", "{port}",
           "--alias", "matrix", "-np", "{concurrency}", "-c", "{context_total}",
           "--kv-unified", "--kv-unified-per-slot", "{context}", "--no-cache-prompt",
           "--spec-type", "none"]
    if prefill_rows is not None:
        cmd.extend(["-b", str(prefill_rows), "-ub", str(prefill_rows)])
    return cmd + (["-ngl", "999", "-fa", "on"] if peer else ["--calibrate", "off"])


def prefill_limits(name, url, log, timeout):
    if name == "goai":
        try:
            with urlopen(url.removesuffix("/v1") + "/props", timeout=timeout) as response:
                plan = json.load(response).get("goai_plan") or {}
        except HTTPError as exc:
            if exc.code != 404:
                raise
            plan = {}
        return {"batch": plan.get("token_budget"), "prefill": plan.get("prefill_chunk")}

    # Old logs can omit these lines. An argument alone cannot confirm the fitted limit.
    text = log.read_text(errors="replace")
    limits = {}
    for key, field in (("batch", "n_batch"), ("prefill", "n_ubatch")):
        values = set(re.findall(rf"\bllama_context:\s+{field}\s*=\s*(\d+)\b", text))
        limits[key] = int(values.pop()) if len(values) == 1 else None
    return limits


def measure(args, report, model, index):
    with model.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    context = ((max(max(args.lengths) + args.output, 72, args.prefill_rows or 0) + 511) // 512) * 512
    # Use the pinned reference tokenizer outside all measured server lifetimes.
    tokenizer = dict(command=command(args.llama, model, True))
    quiet_gpu(args.timeout)
    with launch(tokenizer, 1, context, args.dir / f"{index}-tokens.log", args.timeout) as (url, _, _):
        cases = {n: [dict(length=length, streams=n, prompts=histories(url, length, n, args.timeout))
                     for length in args.lengths] for n in args.streams}
        warmup = histories(url, 64, 1, args.timeout)[0]
    for width, batch in cases.items():
        entry = dict(model=model.name, sha256=sha, cases=batch, runs=[])
        report["models"].append(entry)
        paired(args, report, model, entry, width, context, warmup, index)
        write_atomic(args.dir / "ratios.md", table(report))


def paired(args, report, model, entry, width, context, warmup, index):
    for arm, name in enumerate(ORDER):
        engine = dict(command=command(args.llama if name == "llama.cpp" else args.goai,
                                      model, name == "llama.cpp", args.prefill_rows))
        if name == "llama.cpp":
            engine["command"].extend(["-lv", "4"])  # Include the effective context limits in the startup log.
        log = args.dir / f"{index}-{width}-{arm}.log"
        quiet_gpu(args.timeout)
        launch_start = time.monotonic()
        with launch(engine, width, context, log, args.timeout) as (url, rss, argv):
            ready_s = time.monotonic() - launch_start
            limits = prefill_limits(name, url, log, args.timeout)
            run = dict(engine=name, argv=argv, limits=limits, probes=[])
            entry["runs"].append(run)
            if args.prefill_rows is not None and limits != {"batch": args.prefill_rows, "prefill": args.prefill_rows}:
                write_atomic(args.dir / "results.json", json.dumps(report) + "\n")
                raise ValueError(f"{name} requested {args.prefill_rows} rows, observed {limits} in {log}")
            request_start = time.monotonic()
            first = completion(url, warmup, 8, args.timeout)
            run["startup"] = dict(ready_s=ready_s, first_request=first,
                                  first_text_s=(request_start - launch_start) + first["times"][0])
            for case in entry["cases"]:
                result = probe(url, case["prompts"], args.output, args.timeout)
                run["probes"].append(result)
                run["peak_kib"] = rss.peak
                print(model.name, arm, name, case["length"], case["streams"],
                      *(round(result[k], 2) for k in ("prefill", "decode", "aggregate")), flush=True)
                write_atomic(args.dir / "results.json", json.dumps(report) + "\n")


def matches(probes, streams):
    """Count repeated texts in each engine and matches in both adjacent pairs."""
    hashes = [[r["text_sha256"] for r in p["requests"]] for p in probes]
    if any(len(row) != streams for row in hashes):
        raise ValueError("incomplete request batch")

    def count(left, right):
        return sum(a == b for a, b in zip(hashes[left], hashes[right]))

    return [f"{count(0, 3)}/{streams}", f"{count(1, 2)}/{streams}",
            f"{count(0, 1) + count(3, 2)}/{2 * streams}"]


def table(report):
    goai, llama = (version.splitlines()[0] for version in report["versions"])
    lines = [f"GoAI / llama.cpp on {report['host']['cpu']} with {report['output']} output tokens.",
             "", f"- GoAI `{goai}`", f"- llama.cpp `{llama}`", "",
             "| Model | Input | Streams | Prefill | Decode | Aggregate | GoAI prefill rows | Peer prefill rows | GoAI repeat | Peer repeat | Cross-engine |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in report["models"]:
        if tuple(r["engine"] for r in entry["runs"]) != ORDER:
            raise ValueError("incomplete engine order")
        if any(len(r["probes"]) != len(entry["cases"]) for r in entry["runs"]):
            raise ValueError("incomplete paired probes")
        limits = [run.get("limits") or {} for run in entry["runs"]]
        observed = all(type(limit.get(key)) is int and limit[key] > 0
                       for limit in limits for key in ("batch", "prefill"))
        comparable = observed and limits[0] == limits[3] and limits[1] == limits[2]
        for i, case in enumerate(entry["cases"]):
            cells = [entry["model"], str(case["length"]), str(case["streams"])]
            probes = [run["probes"][i] for run in entry["runs"]]
            for key in ("prefill", "decode", "aggregate"):
                a, b, c, d = [probe[key] for probe in probes]
                if comparable:
                    cells.append(f"{statistics.mean((a / b, d / c)):.3f}×")
                else:
                    cells.append(f"{a / b:.3f}× / {d / c:.3f}×")
            for pair in ((0, 3), (1, 2)):
                cells.append(" / ".join(str(limits[j].get("prefill") or "?") for j in pair))
            cells.extend(matches(probes, case["streams"]))
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "Aggregate includes queueing and prefill. Unknown limits or limits that changed within an engine show both adjacent ratios in run order. Otherwise the table averages those ratios.",
                  "The last three columns count exact output text matches for identical prompt IDs."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goai", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--build", required=True, help="pinned llama.cpp build, e.g. b13435")
    parser.add_argument("--dir", type=Path, required=True, help="new directory for logs and reports")
    parser.add_argument("--lengths", nargs="+", type=int, default=[600, 6400])
    parser.add_argument("--streams", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--prefill-rows", type=int, help="pin and verify both servers' batch and microbatch limits")
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("models", nargs="+", type=Path)
    args = parser.parse_args()
    if min(args.streams + args.lengths + [args.timeout]) < 1 or args.output < 2:
        parser.error("positive dimensions and at least two generated tokens required")
    if args.prefill_rows is not None and args.prefill_rows < max(args.streams):
        parser.error("--prefill-rows must allow at least one row per stream")
    args.goai, args.llama = args.goai.resolve(strict=True), args.llama.resolve(strict=True)
    versions = [subprocess.check_output([p, "--version"], stderr=subprocess.STDOUT, text=True).strip()
                for p in (args.goai, args.llama)]
    if not re.fullmatch(r"b\d+", args.build) or not re.search(
            rf"\bbuild {args.build[1:]}\b", versions[1]):
        parser.error(f"unexpected llama.cpp version {versions[1]}")
    report = dict(host=host_info(), versions=versions, output=args.output, requested_prefill_rows=args.prefill_rows, models=[])
    args.dir.mkdir()
    for i, model in enumerate(args.models):
        measure(args, report, model.resolve(strict=True), i)
    print(table(report))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    main()
