#!/usr/bin/env python3
"""Alternate local OpenAI-compatible inference servers under the same arrival trace."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import groupby, islice
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import socket
import statistics
import subprocess
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from serve_workload import FOLLOW_UPS, WORKLOADS, Job, Workloads


@dataclass
class Sample:
    job: int = 0
    turn: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int | None = None
    completion_tokens: int = 0
    accepted_prediction_tokens: int = 0
    rejected_prediction_tokens: int = 0
    ttft: float | None = None
    tpot: float | None = None
    e2e: float = 0
    queue: float = 0
    event_gaps: list[float] = field(default_factory=list)
    chunks: int = 0
    finish: str = ""
    error: str = ""


def arrivals(rate, count, seed):
    rng = random.Random(seed)
    trace = [0.0]
    for _ in range(count - 1):
        trace.append(trace[-1] + rng.expovariate(rate))
    return trace


def events(response):
    payload = []
    for line in response:
        line = line.rstrip(b"\r\n")
        if not line:
            if payload:
                yield b"\n".join(payload)
                payload.clear()
        elif line.startswith(b"data:"):
            payload.append(line[5:].lstrip(b" "))
    if payload:
        yield b"\n".join(payload)


def response_error(exc):
    if isinstance(exc, HTTPError):
        with exc:
            body = exc.read(2048).decode(errors="replace")
        try:
            error = json.loads(body)["error"]
            body = ": ".join(str(error[k]) for k in ("code", "message") if error.get(k)) or body
        except (ValueError, KeyError, TypeError, AttributeError):
            pass
        return f"HTTP {exc.code}: {str(body)[:240]}"
    return f"{type(exc).__name__}: {exc}"


def chat(url, model, messages, output, structured, options, timeout, due, clock=time.monotonic):
    payload = {
        "temperature": 0, **options, "model": model, "messages": messages,
        "max_tokens": output, "stream": True, "stream_options": {"include_usage": True},
    }
    if structured:
        payload["response_format"] = {"type": "json_object"}
    sample = Sample(queue=max(0.0, clock() - due))
    request = Request(url + "/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json", "Accept": "text/event-stream"})
    pieces = []
    seen_done = False
    first = last = None
    try:
        with urlopen(request, timeout=timeout) as response:
            for event in events(response):
                if event == b"[DONE]":
                    seen_done = True
                    break
                data = json.loads(event)
                if data.get("error"):
                    raise ValueError(str(data["error"]))
                usage = data.get("usage")
                if usage:
                    sample.prompt_tokens = usage["prompt_tokens"]
                    details = usage.get("prompt_tokens_details") or {}
                    cached = details.get("cached_tokens")
                    if type(cached) is int and 0 <= cached <= sample.prompt_tokens:
                        sample.cached_prompt_tokens = cached
                    sample.completion_tokens = usage["completion_tokens"]
                    predictions = usage.get("completion_tokens_details") or {}
                    sample.accepted_prediction_tokens = predictions.get("accepted_prediction_tokens", 0)
                    sample.rejected_prediction_tokens = predictions.get("rejected_prediction_tokens", 0)
                for choice in data.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if content or reasoning:
                        now = clock()
                        sample.chunks += 1
                        if first is None:
                            first = now
                            sample.ttft = first - due
                        else:
                            sample.event_gaps.append(now - last)
                        last = now
                        pieces.append(content)
                    sample.finish = choice.get("finish_reason") or sample.finish
        if not seen_done or not sample.finish or sample.prompt_tokens <= 0 or first is None:
            raise ValueError("incomplete stream or missing usage")
        if sample.completion_tokens > 1 and sample.chunks > 1:
            sample.tpot = (last - first) / (sample.completion_tokens - 1)
        if structured:
            parsed = json.loads("".join(pieces))
            if not isinstance(parsed, dict) or not {"finding", "measurement"} <= parsed.keys():
                raise ValueError("structured output omitted requested object keys")
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as exc:
        sample.error = response_error(exc)
    sample.e2e = clock() - due
    return sample, "".join(pieces)


def run_job(url, engine, job: Job, timeout, due):
    messages = [m.copy() for m in job.messages]
    samples = []
    for turn, output in enumerate(job.outputs):
        if turn:
            due = time.monotonic()
        sample, content = chat(url, engine["model"], messages, output, job.structured,
                               engine.get("request_options", {}) | job.options, timeout, due)
        sample.turn = turn + 1
        samples.append(sample)
        if sample.error or turn + 1 == len(job.outputs):
            break
        messages += [
            {"role": "assistant", "content": content},
            {"role": "user", "content": FOLLOW_UPS[turn]},
        ]
    return samples


def run_trace(url, engine, jobs, trace, concurrency, timeout):
    batches = []
    active = peak = 0
    lock = threading.Lock()

    def run(index, job, due):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            samples = run_job(url, engine, job, timeout, due)
            for sample in samples:
                sample.job = index
            return samples
        finally:
            with lock:
                active -= 1

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        start = time.monotonic()
        for index, (job, offset) in enumerate(zip(jobs, trace, strict=True), start=1):
            due = start + offset
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            batches.append(pool.submit(run, index, job, due))
        samples = [s for batch in batches for s in batch.result()]
        elapsed = time.monotonic() - start
    finally:
        # If interrupted, let launch stop the server before waiting on active HTTP reads.
        pool.shutdown(wait=False, cancel_futures=True)
    return samples, elapsed, peak


def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    rank = max(0, math.ceil(len(values) * p / 100) - 1)
    return values[rank] * 1000


def summarize(samples, elapsed):
    successful = [s for s in samples if not s.error]
    cached = [s.cached_prompt_tokens for s in successful if s.cached_prompt_tokens is not None]
    stream_itl = [statistics.median(s.event_gaps) for s in successful if s.event_gaps]
    metrics = {
        "requests": len(samples),
        "streams_with_itl": len(stream_itl),
        "median_per_stream_itl_ms": statistics.median(stream_itl) * 1000 if stream_itl else None,
        "succeeded": len(successful),
        "failed": len(samples) - len(successful),
        "request_s": len(successful) / elapsed,
        "output_tok_s": sum(s.completion_tokens for s in successful) / elapsed,
        "median_input_tokens": statistics.median(s.prompt_tokens for s in successful) if successful else None,
        "median_cached_prompt_tokens": statistics.median(cached) if cached else None,
        "accepted_prediction_tokens": sum(s.accepted_prediction_tokens for s in successful),
        "rejected_prediction_tokens": sum(s.rejected_prediction_tokens for s in successful),
        "errors": sorted({s.error for s in samples if s.error}),
    }
    for name, data in (
        ("ttft", [s.ttft for s in successful if s.ttft is not None]),
        ("e2e", [s.e2e for s in successful]),
        ("tpot", [s.tpot for s in successful if s.tpot is not None]),
        ("itl", [gap for s in successful for gap in s.event_gaps]),
    ):
        for p in (50, 99):
            metrics[f"{name}_p{p}_ms"] = percentile(data, p)
    return metrics


def summarize_turns(samples, expected):
    groups = [[] for _ in expected]
    for sample in samples:
        groups[sample.turn - 1].append(sample)
    summaries = []
    for turn, (group, planned) in enumerate(zip(groups, expected, strict=True), start=1):
        good = [s for s in group if not s.error]
        observed = [s for s in good if s.cached_prompt_tokens is not None
                    and 0 <= s.cached_prompt_tokens <= s.prompt_tokens]
        prompt_tokens = sum(s.prompt_tokens for s in observed)
        reused = sum(s.cached_prompt_tokens for s in observed)
        record = {"turn": turn, "planned": planned, "requests": len(group),
                  "succeeded": len(good), "cache_reports": len(observed),
                  "cache_misses": sum(s.cached_prompt_tokens == 0 for s in observed),
                  "reported_prompt_tokens": prompt_tokens, "cached_prompt_tokens": reused}
        for name, values in (
            ("client_queue", [s.queue for s in good]),
            ("request_ttft", [max(0.0, s.ttft - s.queue) for s in good if s.ttft is not None]),
            ("tpot", [s.tpot for s in good if s.tpot is not None]),
        ):
            for p in (50, 99):
                record[f"{name}_p{p}_ms"] = percentile(values, p)
        summaries.append(record)
    return summaries


class PeakRSS:
    """Track sampled RSS of the server and its descendants in KiB."""

    def __init__(self, pid):
        self.pid = pid
        self.peak = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
                processes = {pid: (parent, rss) for pid, parent, rss in
                             (map(int, row.split()) for row in rows.splitlines())}
                included = {self.pid}
                while True:
                    children = {pid for pid, (parent, _) in processes.items() if parent in included}
                    if children <= included:
                        break
                    included |= children
                self.peak = max(self.peak, sum(processes[p][1] for p in included if p in processes))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            self.stop.wait(0.25)

    def close(self):
        self.stop.set()
        self.thread.join()


def wait_ready(proc, url, timeout):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with status {proc.returncode}")
        try:
            with urlopen(url + "/health", timeout=2):
                return
        except (URLError, OSError):
            time.sleep(0.25)
    raise RuntimeError("server did not become ready")


def stop_process(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def total_context(engine, concurrency, context_size):
    requested = context_size * concurrency
    return min(requested, engine.get("context_pool_limit", requested))


def engine_args(engine, host, port, concurrency, context_size):
    url = f"http://{host}:{port}"
    capacity = total_context(engine, concurrency, context_size)
    return [arg.format(host=host, port=port, url=url, concurrency=concurrency,
                       context=context_size, context_total=capacity) for arg in engine["command"]]


@contextmanager
def launch(engine, concurrency, context_size, log, timeout):
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, 0))
        port = sock.getsockname()[1]
    url = f"http://{host}:{port}"
    args = engine_args(engine, host, port, concurrency, context_size)
    with log.open("w") as out:
        proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                env=os.environ | engine.get("env", {}))
        rss = PeakRSS(proc.pid)
        rss.thread.start()
        try:
            wait_ready(proc, url, timeout)
            yield url + "/v1", rss, args
        finally:
            rss.close()
            stop_process(proc)


def host_info():
    def sysctl(name):
        try:
            return subprocess.check_output(["sysctl", "-n", name], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    memory = sysctl("hw.memsize")
    return {"os": platform.platform(), "arch": platform.machine(),
            "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "memory_bytes": int(memory) if memory.isdecimal() else None}

def run_plan(args, engines):
    for repeat in range(args.repeats):
        for wi, workload in enumerate(args.workloads):
            for ci, concurrency in enumerate(args.concurrency):
                # Rotate the first engine across cases and reverse on repetitions.
                offset = (wi + ci) % len(engines)
                order = engines[offset:] + engines[:offset]
                if repeat % 2:
                    order.reverse()
                for engine in order:
                    yield repeat + 1, workload, concurrency, engine


def run_key(run):
    return run.get("repeat"), run.get("workload"), run.get("concurrency"), run.get("engine")


def comparison_fingerprint(jobs, traces):
    source = Path(__file__)
    digest = hashlib.sha256()
    for path in (source, source.with_name("serve_workload.py")):
        digest.update(path.read_bytes())
    for name in sorted(jobs):
        digest.update(json.dumps([name, traces[name], [asdict(job) for job in jobs[name]]],
                                 sort_keys=True).encode())
    return digest.hexdigest()


def compare(args, engines, workloads):
    for engine in engines:
        if total_context(engine, 1, args.context) < args.context:
            raise ValueError(f"{engine['name']} context_pool_limit must fit one request of {args.context} tokens")
    jobs = {w: workloads.jobs(w, args.requests) for w in args.workloads}
    traces = {w: arrivals(args.rate, args.requests, args.seed) for w in args.workloads}
    turns = {w: [sum(len(job.outputs) > i for job in workload_jobs)
                 for i in range(max(len(job.outputs) for job in workload_jobs))]
             for w, workload_jobs in jobs.items()}
    plan = list(run_plan(args, engines))
    report = {
        "machine": platform.platform(), "host": host_info(),
        "engines": engines, "python": platform.python_version(),
        "transformers": args.transformers_version,
        "seed": args.seed, "arrival_rate_jobs_s": args.rate, "jobs": args.requests,
        "context": args.context, "agent_prefix": args.agent_prefix,
        "workloads": list(args.workloads), "concurrency": list(args.concurrency),
        "repeats": args.repeats, "timeout": args.timeout,
        "fingerprint": comparison_fingerprint(jobs, traces),
        "tokenizer": str(args.tokenizer.resolve()),
        "timing": "TTFT and E2E include client queueing. ITL percentiles pool event gaps. Stream ITL is the median of per-stream median gaps.",
        "memory": "Peak sampled RSS of server and descendants; shared pages may be counted twice.",
        "runs": [],
    }
    if args.resume:
        previous = json.loads(args.output.read_text())
        if not isinstance(previous, dict) or any(
            key != "runs" and previous.get(key) != value for key, value in report.items()
        ):
            raise ValueError("resume requires the original engines, settings, workloads and benchmark version")
        runs = previous.get("runs")
        expected = [(repeat, workload, concurrency, engine["name"])
                    for repeat, workload, concurrency, engine in plan]
        if (not isinstance(runs, list) or len(runs) > len(expected) or
                any(not isinstance(run, dict) or ("summary" not in run and "error" not in run) for run in runs) or
                [run_key(run) for run in runs] != expected[:len(runs)]):
            raise ValueError("resume report has an invalid run sequence")
        report["runs"] = runs
        if len(runs) == len(plan):
            write_report(args.output, report)
    else:
        write_report(args.output, report)
    session = datetime.now(timezone.utc).isoformat()
    pending = plan[len(report["runs"]):]
    if args.max_cases is not None:
        cases = groupby(pending, key=lambda arm: arm[:3])
        pending = [arm for _, case in islice(cases, args.max_cases) for arm in case]
    for repeat, workload, concurrency, engine in pending:
        name = f"{repeat}-{workload}-{concurrency}-{engine['name']}"
        print(name, flush=True)
        log = args.output.parent / f"{args.output.stem}-{name}.log"
        run = {"engine": engine["name"], "workload": workload, "concurrency": concurrency,
               "repeat": repeat, "log": log.name, "session": session,
               "planned_requests": sum(turns[workload])}
        if any("{context_total}" in arg for arg in engine["command"]):
            run["context_total"] = total_context(engine, concurrency, args.context)
        try:
            with launch(engine, concurrency, args.context, log, args.timeout) as (url, rss, argv):
                run["command"] = argv
                warm = [{"role": "user", "content": "Say hello."}]
                sample, _ = chat(url, engine["model"], warm, 8, False,
                                 engine.get("request_options", {}), args.timeout, time.monotonic())
                if sample.error:
                    raise RuntimeError("warmup: " + sample.error)
                samples, elapsed, peak = run_trace(url, engine, jobs[workload], traces[workload],
                                                 concurrency, args.timeout)
                run.update(summary=summarize(samples, elapsed), samples=[asdict(s) for s in samples],
                           elapsed=elapsed, peak_workers=peak, peak_rss_mib=rss.peak / 1024)
                if len(turns[workload]) > 1:
                    run["turns"] = summarize_turns(samples, turns[workload])
        except (OSError, RuntimeError) as exc:
            run["error"] = str(exc)
        report["runs"].append(run)
        write_report(args.output, report)
    return report


def write_atomic(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_report(path, report):
    write_atomic(path, json.dumps(report, indent=2) + "\n")
    table = path.with_suffix(".md")
    if table == path:
        table = path.with_suffix(".report.md")
    write_atomic(table, markdown(report))

def markdown(report):
    lines = [
        "# OpenAI-compatible serving comparison", "",
        f"Machine: `{report['machine']}`.",
        f"Poisson arrivals at {report['arrival_rate_jobs_s']} jobs/s, seed {report['seed']}, "
        f"{report['jobs']} jobs per run, context limit {report['context']}.", "",
        report["timing"], report["memory"], "",
    ]
    host = report.get("host", {})
    if host.get("cpu"):
        lines.insert(4, f"CPU: {host['cpu']}; memory: {host.get('memory_bytes') or 'unknown'} bytes.")
    for engine in report["engines"]:
        ceiling = engine.get("context_pool_limit")
        pool = f" Shared context pool ceiling {ceiling:,} tokens." if ceiling is not None else ""
        lines.append(f"- {engine['name']} {engine['version']} with `{engine['checkpoint']}`.{pool}")
    lines.extend(["", "| Workload | Concurrency cap | Peak workers | Engine | Success / planned | Requests/s | Output tok/s | Input tok | TTFT p50/p99 ms | ITL p50/p99 ms | Stream ITL ms | TPOT p50/p99 ms | E2E p99 ms | Peak RSS MiB |",
                  "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    groups = {}
    for run in report["runs"]:
        groups.setdefault((run["workload"], run["concurrency"], run["engine"]), []).append(run)
    failures = []
    for (workload, concurrency, engine), runs in groups.items():
        stats = [r["summary"] for r in runs if "summary" in r]
        def median(name):
            values = [s[name] for s in stats if s[name] is not None]
            return f"{statistics.median(values):.1f}" if values else "—"
        def pair(name):
            return f"{median(name+'_p50_ms')} / {median(name+'_p99_ms')}"
        for r in runs:
            if "error" in r:
                failures.append(f"- {engine} / {workload} / {concurrency}: {r['error']}. See `{r['log']}`.")
        for error in sorted({e for s in stats for e in s["errors"]}):
            failures.append(f"- {engine} / {workload} / {concurrency}: {error}.")
        good = sum(s["succeeded"] for s in stats)
        planned = sum(r["planned_requests"] for r in runs)
        rss = [r["peak_rss_mib"] for r in runs if "peak_rss_mib" in r]
        rss_cell = f"{max(rss):.1f}" if rss else "—"
        peak = max((r.get("peak_workers", 0) for r in runs), default=0)
        lines.append(f"| {workload} | {concurrency} | {peak} | {engine} | {good}/{planned} | {median('request_s')} | {median('output_tok_s')} | {median('median_input_tokens')} | {pair('ttft')} | {pair('itl')} | {median('median_per_stream_itl_ms')} | {pair('tpot')} | {median('e2e_p99_ms')} | {rss_cell} |")
    lines.extend(["", "Rate and latency cells are medians across runs. Peak RSS is the largest sample across runs."])
    if len({r.get("session") for r in report["runs"]}) > 1:
        lines.extend(["", "This comparison resumed across multiple sessions. Session start times are recorded in JSON."])
    lines.extend(markdown_turns(groups))
    if failures:
        lines.extend(["", "## Failures", "", *failures])
    return "\n".join(lines) + "\n"

def markdown_turns(groups):
    rows = []
    for (workload, concurrency, engine), runs in groups.items():
        by_turn = {}
        for run in runs:
            for turn in run.get("turns", ()):
                by_turn.setdefault(turn["turn"], []).append(turn)
        for turn, measures in sorted(by_turn.items()):
            def total(key):
                return sum(m[key] for m in measures)
            def latency_pair(key):
                cells = []
                for p in (50, 99):
                    values = [m[f"{key}_p{p}_ms"] for m in measures if m[f"{key}_p{p}_ms"] is not None]
                    cells.append(f"{statistics.median(values):.1f}" if values else "—")
                return " / ".join(cells)
            cache_reports, prompt = total("cache_reports"), total("reported_prompt_tokens")
            misses = f"{total('cache_misses')}/{cache_reports}" if cache_reports else "—"
            reused = f"{100 * total('cached_prompt_tokens') / prompt:.1f}%" if prompt else "—"
            rows.append(f"| {workload} | {concurrency} | {engine} | {turn} | {total('succeeded')}/{total('planned')} | "
                        f"{latency_pair('client_queue')} | {latency_pair('request_ttft')} | "
                        f"{latency_pair('tpot')} | {misses} | {reused} |")
    if not rows:
        return []
    return ["", "## Multi-turn diagnostics", "",
            "Request TTFT starts at HTTP submission and includes queueing inside the server. "
            "Cache misses count requests whose reported cached-token count is zero. "
            "Cache reuse is the fraction of reported prompt tokens reused. Missing cache telemetry is excluded.",
            "",
            "| Workload | Concurrency cap | Engine | Turn | Success / planned | Client queue p50/p99 ms | Request TTFT p50/p99 ms | TPOT p50/p99 ms | Cache misses / reported | Cached prompt tokens |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *rows]


def load_manifest(path):
    engines = json.loads(path.read_text())
    if not isinstance(engines, list) or not engines:
        raise ValueError("manifest must contain a nonempty array of engines")
    for e in engines:
        for field in ("name", "command", "version", "model", "checkpoint"):
            if not e.get(field):
                raise ValueError(f"engine requires {field}")
        if not e["name"].replace("-", "").replace("_", "").replace(".", "").isalnum():
            raise ValueError("engine names must be safe filename components")
        if not isinstance(e["command"], list) or not all(isinstance(arg, str) for arg in e["command"]):
            raise ValueError("engine commands must contain argv strings")
        if "context_pool_limit" in e:
            ceiling = e["context_pool_limit"]
            if type(ceiling) is not int or ceiling <= 0:
                raise ValueError("context_pool_limit must be a positive integer token count")
            if not any("{context_total}" in arg for arg in e["command"]):
                raise ValueError("context_pool_limit requires {context_total} in the engine command")
    if len({e["name"] for e in engines}) != len(engines):
        raise ValueError("engine names must be unique")
    return engines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue run order from the report at --output")
    parser.add_argument("--max-cases", type=int, help="exit after this many complete engine comparisons")
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=WORKLOADS)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2, 4, 8, 16, 64])
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--rate", type=float, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1867)
    parser.add_argument("--context", type=int, default=9216)
    parser.add_argument("--agent-prefix", type=int, choices=range(4096, 8193), default=4096,
                        metavar="4096..8192")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases <= 0:
        parser.error("--max-cases must be positive")
    if min(*args.concurrency, args.requests, args.repeats, args.context) <= 0 or not (
        math.isfinite(args.rate) and math.isfinite(args.timeout) and min(args.rate, args.timeout) > 0
    ):
        parser.error("capacities, arrival rate and timeout must be positive")
    if len(set(args.workloads)) != len(args.workloads) or len(set(args.concurrency)) != len(args.concurrency):
        parser.error("workloads and concurrency values must be unique")
    if "mixed" in args.workloads and args.requests < 3:
        parser.error("mixed needs at least three requests")
    from importlib.metadata import version
    from transformers import AutoTokenizer

    args.transformers_version = version("transformers")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(args.output.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another comparison is writing to the output report")
        try:
            compare(args, load_manifest(args.engines), Workloads(tokenizer, args.agent_prefix))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


def interrupt(signum, _frame):
    raise KeyboardInterrupt(signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt as exc:
        raise SystemExit(128 + (exc.args[0] if exc.args else signal.SIGINT)) from None
