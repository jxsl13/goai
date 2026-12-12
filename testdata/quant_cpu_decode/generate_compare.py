#!/usr/bin/env python3
"""Compare default GoAI generation and CPU-only llama.cpp in fresh processes."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
PHASES = ("prefill_tok_s", "decode_tok_s")

# The build overlay timestamps the first logit without wrapping Greedy.
# A sampler wrapper would force Generate to copy each logit row to float64.
PROBE = r"""
package main

import (
	"encoding/json"
	"os"
	"strconv"
	"time"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	// AMX capability check
	raw, err := gguf.OpenRaw(os.Args[1])
	check(err)
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	check(err)
	defer model.Close()

	prefix, err := strconv.Atoi(os.Args[2])
	check(err)
	steps, err := strconv.Atoi(os.Args[3])
	check(err)
	prompt := make([]int, prefix)
	for i := range prompt {
		prompt[i] = 45 + i*15337%25000
	}
	var rates [4][2]float64
	for r := -1; r < len(rates); r++ {
		var first time.Time
		// AMX counter before request
		nlp.BenchmarkLlamaFirstLogits = func() { first = time.Now() }
		start := time.Now()
		out, err := model.Generate(prompt, steps+1, nlp.Greedy())
		check(err)
		finish := time.Now()
		// AMX counter after request
		if len(out) != prefix+steps+1 || first.IsZero() {
			panic("generation did not reach the requested length")
		}
		if r >= 0 {
			rates[r][0] = float64(prefix) / first.Sub(start).Seconds()
			rates[r][1] = float64(steps) / finish.Sub(first).Seconds()
		}
	}
	check(json.NewEncoder(os.Stdout).Encode(rates))
}
"""


def build_probe(work, env, require_amx):
    source = ROOT / "nlp" / "quant_llama_decode.go"
    text = source.read_text()
    marker = "\tfor generated := 0; generated < maxNew; generated++ {\n"
    if text.count(marker) != 1:
        raise SystemExit("Cannot locate the first-logit boundary in QuantLlama.Generate")
    hook = "\tif BenchmarkLlamaFirstLogits != nil { BenchmarkLlamaFirstLogits() }\n"
    patched = work / "quant_llama_decode.go"
    text = text.replace(marker, hook + marker) + "\nvar BenchmarkLlamaFirstLogits func()\n"
    replacements = {str(source): str(patched)}
    program = PROBE
    if require_amx:
        target = subprocess.check_output(
            ["go", "env", "GOOS", "GOARCH"], cwd=ROOT, env=env, text=True,
        ).split()
        if target != ["darwin", "arm64"]:
            raise SystemExit("--require-amx needs a native darwin/arm64 Go build")
        amx_source = ROOT / "internal" / "bf16amx" / "multiply_f16_darwin_arm64.go"
        amx_patched = work / amx_source.name
        amx_text = amx_source.read_text()
        success = "\treturn true\n}\n"
        if amx_text.count(success) != 1:
            raise SystemExit("Cannot locate the completed FP16 AMX product")
        amx_text = amx_text.replace('import (\n', 'import (\n\t"sync/atomic"\n', 1)
        amx_patched.write_text(
            amx_text.replace(success, "\tBenchmarkF16Calls.Add(1)\n" + success)
            + "\nvar BenchmarkF16Calls atomic.Uint64\n"
        )
        replacements[str(amx_source)] = str(amx_patched)
        text = text.replace('import (\n', 'import (\n\t"github.com/jxsl13/goai/internal/bf16amx"\n', 1)
        text += """
func BenchmarkAMXAvailable() bool { return bf16amx.Available() }
func BenchmarkAMXCalls() uint64 { return bf16amx.BenchmarkF16Calls.Load() }
"""
        program = program.replace(
            "// AMX capability check",
            'if !nlp.BenchmarkAMXAvailable() { panic("FP16 AMX is unavailable in this process") }',
        ).replace(
            "// AMX counter before request", "amxBefore := nlp.BenchmarkAMXCalls()",
        ).replace(
            "// AMX counter after request",
            'if nlp.BenchmarkAMXCalls() == amxBefore { panic("expected an FP16 AMX product in every request") }',
        )
    patched.write_text(text)
    probe = work / "main.go"
    probe.write_text(program)
    overlay = work / "overlay.json"
    overlay.write_text(json.dumps({"Replace": replacements}))
    binary = work / "generate"
    subprocess.run(
        ["go", "build", "-overlay", str(overlay), "-o", str(binary), str(probe)],
        cwd=ROOT, env=env, check=True,
    )
    return binary


def measure_goai(binary, model, prefix, steps, env):
    command = [str(binary), str(model), str(prefix), str(steps)]
    samples = json.loads(subprocess.check_output(command, env=env))
    return dict(zip(PHASES, (median(column) for column in zip(*samples))))


def measure_llama(binary, model, prefix, steps, workers, build):
    common = [
        str(binary), "-m", str(model), "-ngl", "0", "-dev", "none", "-nopo", "1",
        "-t", str(workers), "-ctk", "f32", "-ctv", "f32", "--repack", "1", "-r", "3", "-o", "json",
    ]
    rates = []
    for phase in (["-p", str(prefix), "-n", "0"], ["-p", "0", "-n", str(steps), "-d", str(prefix)]):
        result, = json.loads(subprocess.check_output(common + phase, stderr=subprocess.DEVNULL))
        if result["build_number"] != build:
            raise SystemExit(f"Expected llama.cpp b{build}, got b{result['build_number']}")
        rates.append(median(result["samples_ts"]))
    return dict(zip(PHASES, rates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("llama_bench", type=Path)
    parser.add_argument("--reference-build", type=int, required=True, help="published llama.cpp build number")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--prefix", type=int, default=128, help="prefill token count")
    parser.add_argument("--decode-steps", type=int, default=32, help="single-token steps after prefill")
    parser.add_argument("--require-amx", action="store_true", help="require an FP16 AMX product in every GoAI request")
    args = parser.parse_args()
    if min(args.workers, args.pairs, args.reference_build, args.prefix, args.decode_steps) < 1:
        parser.error("numeric options must be positive")
    env = os.environ | {"CGO_ENABLED": "1", "GOEXPERIMENT": "", "GOFLAGS": "", "GOMAXPROCS": str(args.workers)}
    model = args.model.resolve(strict=True)
    llama = args.llama_bench.resolve(strict=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    records = []
    with tempfile.TemporaryDirectory(prefix="goai-quant-generation-") as directory:
        binary = build_probe(Path(directory), env, args.require_amx)
        for i in range(args.pairs):
            if i % 2:
                c = measure_llama(llama, model, args.prefix, args.decode_steps, args.workers, args.reference_build)
                g = measure_goai(binary, model, args.prefix, args.decode_steps, env)
            else:
                g = measure_goai(binary, model, args.prefix, args.decode_steps, env)
                c = measure_llama(llama, model, args.prefix, args.decode_steps, args.workers, args.reference_build)
            records.append({"goai": g, "llama_cpp": c})
            print(f"Pair {i+1}/{args.pairs} complete", file=sys.stderr)
    json.dump(
        {
            "prefix_tokens": args.prefix,
            "decode_steps": args.decode_steps,
            "goai_fp16_amx_verified": args.require_amx,
            "workers": args.workers,
            "llama_cpp_build": args.reference_build,
            "go_version": subprocess.check_output(["go", "version"], env=env, text=True).strip(),
            "goai_commit": commit,
            "goai_worktree_dirty": dirty,
            "pairs": records,
        },
        sys.stdout,
        indent=2,
    )
    print()


if __name__ == "__main__":
    main()
