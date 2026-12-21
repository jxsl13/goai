# Reproduce the serving comparison

`serve_compare.py` starts one OpenAI-compatible server at a time on loopback. It
warms the model, sends the same seeded Poisson arrival trace to each engine, and
rotates and reverses the order across cases and repetitions. The client queues
jobs when the concurrency cap is reached. The report includes peak active
workers alongside the configured cap. The success column uses the total
number of planned turns, including turns skipped after an earlier failure. TTFT and end-to-end latency include
client queue time. The multi-turn table also reports client queue time and
request TTFT by turn. Request TTFT starts at HTTP submission and includes
any queue inside the server. Cache reuse and misses include only requests
whose engine reported the cached token count.

Use current engine releases. Download matching checkpoints in the 4-bit class
and keep their exact revisions or hashes in the manifest. GoAI and llama.cpp can
share one GGUF. oMLX and vllm-metal use the corresponding MLX-format checkpoint. The two
formats can use different quantization layouts and produce different text.

Copy `serve_engines.example.json` and update the build versions, executable paths and model paths. The
example matches Qwen3.5-9B on Apple Silicon. Each command is an argument array
with placeholders for `{host}`, `{port}`, `{concurrency}`, and `{context}`. A
server that uses one context pool for all sequences can use `{context_total}`.
By default it expands to context multiplied by concurrency. Set the engine's
`context_pool_limit` to cap that value without changing `{context}`. Report JSON
records the resulting shared pool for each case, including a failed startup.
The Qwen3.5-9B example gives GoAI and vllm-metal 6 GiB KV budgets and caps
llama.cpp's unified pool at 196,608 tokens (about 6 GiB of F16 attention KV).
The llama.cpp command still caps each slot with `--kv-unified-per-slot {context}`.
Workload-independent request options can be set per engine. The example
sets thinking off for GoAI and vllm-metal to keep the workload consistent
as server defaults change. The example binds vllm-metal’s local
Gloo process group to `lo0` so startup does not depend on resolving the Mac’s
hostname.

Build the current GoAI server with `go build -o gollama ./cmd/gollama`.
Use the current llama-server release and a vllm-metal environment with its
compatible vLLM release. Install `transformers` and `jinja2` in a Python 3.12
benchmark environment and give the harness the local tokenizer directory from
the MLX checkpoint.

```sh
python internal/benchcompare/serve_compare.py \
  --engines /path/to/engines.json \
  --tokenizer /path/to/Qwen3.5-9B-4bit \
  --workloads short agent long mixed structured \
  --concurrency 1 2 4 8 16 64 \
  --rate 2 --requests 64 --repeats 3 --seed 1867 \
  --output /tmp/gollama-results.json
```

For the Qwen3.5-9B M2 Pro agent sweep, use the example manifest with the
executable and checkpoint paths set locally:

```sh
python internal/benchcompare/serve_compare.py \
  --engines /path/to/engines.json \
  --tokenizer /path/to/Qwen3.5-9B-4bit \
  --workloads agent --concurrency 1 2 4 8 16 64 \
  --requests 64 --rate 32 --context 9216 --agent-prefix 4096 \
  --repeats 1 --seed 1867 --timeout 1500 \
  --output /tmp/gollama-agent.json
```

The JSON report is updated as each engine finishes a run. After an interruption,
repeat the same command with `--resume` and the same output path to continue in
the original engine order. Resume checks the host configuration, engine
manifest, run settings, and workload trace. A completed run that recorded an
engine error stays in the report. Record updated engines or changed workload
settings in a new comparison. The JSON identifies the session for each run,
and the table identifies comparisons resumed across sessions.
Use `--max-cases N` to stop after comparing all engines for N workload,
concurrency, and repetition combinations. Resume with any positive case
limit, or omit it to finish the sweep.

For the oMLX entry, point `./omlx-cli` at the CLI in the macOS release
bundle and `--model-dir` at the parent of the MLX checkpoint directory.
Keep its benchmark state in a separate writable directory. Confirm the
startup log names the native batched engine and the expected model. oMLX
can also serve GGUF through an external engine. That configuration would
measure a different backend. The example uses oMLX's default model
context and cache policy; the command caps concurrency. For cold-prompt
measurements disable caching and verify the returned prompt-token usage.
[Native three-engine prefill comparison](../../docs/perf-notes-omlx.md)

The workloads include a 128-token chat with a 256-token output budget, a
three-turn agent conversation with a 4,096-token shared prefix and 200 output
tokens per turn, long prompts with short responses, a mix with two long
outliers, and a JSON object request. Set `--agent-prefix` to a value up to 8,192
to measure a longer shared prefix. Input lengths are calibrated using the
local chat template. Actual input and output token counts come from each
engine's streamed usage events.

The `mixed-samplers` workload uses 128-token prompts and a 96-token output
budget. It alternates JSON-guided requests, greedy requests, and seeded requests
at temperature 0.8 and top-p 0.9. Choose this workload with `--concurrency 64
--requests 64 --rate 32 --context 1024` to reproduce the 64-slot sampling burst.
Set `speculative` to `false` in the GoAI manifest's request options to measure
the sampler without speculative decoding.

The run writes JSON samples, a Markdown table, and per-server logs. ITL measures
the time between SSE events carrying content or reasoning. One event can
contain multiple tokens. ITL p50 and p99 pool all gaps from successful
requests. Stream ITL takes the median gap within each successful response,
then the median across responses, so longer streams get the same weight as
short ones. The JSON fields `median_per_stream_itl_ms` and `streams_with_itl`
give this value and its sample count. Responses with fewer than two timed
events contribute no gaps. If none qualify, Stream ITL is unavailable.
TPOT uses the reported completion token count. Peak RSS is sampled for the
server and its descendants and may count shared pages more than once. Start
failures, rejected structured requests, and incomplete streams appear in the
report and do not count as successful throughput.

References

- [oMLX releases](https://github.com/jundot/omlx/releases)
- [vllm-metal releases](https://github.com/vllm-project/vllm-metal/releases)
- [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)
- [MLX Qwen3.5-9B 4-bit model](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit)
