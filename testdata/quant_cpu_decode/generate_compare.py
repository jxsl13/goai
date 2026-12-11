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
PREFIX = 128
STEPS = 32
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
		nlp.BenchmarkLlamaFirstLogits = func() { first = time.Now() }
		start := time.Now()
		out, err := model.Generate(prompt, steps+1, nlp.Greedy())
		check(err)
		finish := time.Now()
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


def build_probe(work, env):
    source = ROOT / "nlp" / "quant_llama_decode.go"
    text = source.read_text()
    marker = "\tfor generated := range maxNew {\n"
    if text.count(marker) != 1:
        raise SystemExit("Cannot locate the first-logit boundary in QuantLlama.Generate")
    hook = "\tif BenchmarkLlamaFirstLogits != nil { BenchmarkLlamaFirstLogits() }\n"
    patched = work / "quant_llama_decode.go"
    patched.write_text(text.replace(marker, hook + marker) + "\nvar BenchmarkLlamaFirstLogits func()\n")
    probe = work / "main.go"
    probe.write_text(PROBE)
    overlay = work / "overlay.json"
    overlay.write_text(json.dumps({"Replace": {str(source): str(patched)}}))
    binary = work / "generate"
    subprocess.run(
        ["go", "build", "-overlay", str(overlay), "-o", str(binary), str(probe)],
        cwd=ROOT, env=env, check=True,
    )
    return binary


def measure_goai(binary, model, env):
    command = [str(binary), str(model), str(PREFIX), str(STEPS)]
    samples = json.loads(subprocess.check_output(command, env=env))
    return dict(zip(PHASES, (median(column) for column in zip(*samples))))


def measure_llama(binary, model, workers, build):
    common = [
        str(binary), "-m", str(model), "-ngl", "0", "-dev", "none", "-nopo", "1",
        "-t", str(workers), "-ctk", "f32", "-ctv", "f32", "--repack", "1", "-r", "3", "-o", "json",
    ]
    rates = []
    for phase in (["-p", str(PREFIX), "-n", "0"], ["-p", "0", "-n", str(STEPS), "-d", str(PREFIX)]):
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
    args = parser.parse_args()
    if min(args.workers, args.pairs, args.reference_build) < 1:
        parser.error("workers, pairs and reference-build must be positive")
    env = os.environ | {"CGO_ENABLED": "1", "GOEXPERIMENT": "", "GOFLAGS": "", "GOMAXPROCS": str(args.workers)}
    model = args.model.resolve(strict=True)
    llama = args.llama_bench.resolve(strict=True)
    records = []
    with tempfile.TemporaryDirectory(prefix="goai-quant-generation-") as directory:
        binary = build_probe(Path(directory), env)
        for i in range(args.pairs):
            if i % 2:
                c = measure_llama(llama, model, args.workers, args.reference_build)
                g = measure_goai(binary, model, env)
            else:
                g = measure_goai(binary, model, env)
                c = measure_llama(llama, model, args.workers, args.reference_build)
            records.append({"goai": g, "llama_cpp": c})
            print(f"Pair {i+1}/{args.pairs} complete", file=sys.stderr)
    json.dump(
        {
            "prefix_tokens": PREFIX,
            "decode_steps": STEPS,
            "workers": args.workers,
            "llama_cpp_build": args.reference_build,
            "go_version": subprocess.check_output(["go", "version"], env=env, text=True).strip(),
            "goai_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "pairs": records,
        },
        sys.stdout,
        indent=2,
    )
    print()


if __name__ == "__main__":
    main()
