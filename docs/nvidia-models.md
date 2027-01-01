# NVIDIA language model coverage

Select the decoder from the checkpoint metadata. NVIDIA publishes
different architectures under the same model family name. Even a
single Hugging Face model class can produce different GGUF layouts.

## Nemotron text decoders

| GGUF architecture | CPU entry point | Metal serving | Layer layout |
| --- | --- | --- | --- |
| `nemotron` | `nlp.QuantModelFromGGUF` or `nlp.QuantNemotronFromGGUF` | [Batched F16 KV](#batched-mini-4b-on-metal) | LayerNorm1P transformer with partial rotary attention |
| `nemotron_h` | `nlp.QuantModelFromGGUF` | Single stream | Mamba-2, attention without rotary embedding and dense squared-ReLU blocks |
| `nemotron_h_moe` | `nlp.QuantModelFromGGUF` | Single stream | Mamba-2, attention and routed squared-ReLU experts with optional shared experts |

For hybrid models use `gpu.ProfileGGUF` before `gpu.NewMetalFromGGUF`.
The memory plan charges recurrent state per stream and attention KV
per token. Keep the GGUF mapping open for the decoder's lifetime.
Check [the existing Lightning measurements](perf-notes-gguf-coverage.md#nemotron-h-hybrid-text-decoding)
for the routed path.

The [4B configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/blob/main/config.json)
and [30B configuration](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/blob/main/config.json)
both declare `NemotronHForCausalLM`. The dense GGUF uses the
`nemotron_h.` namespace. Read per-layer KV head counts and
feed-forward widths to identify the actual blocks. Only blocks with
both counts zero run Mamba-2. The 4B model has 42 blocks, four
attention layers with 40 query heads and eight KV heads, and 80-wide
Mamba heads. Its attention head width is 128. Deriving either head
width from the residual width would give the wrong shape.

## How to audit another release

The [NVIDIA text-generation catalog](https://huggingface.co/api/models?author=nvidia&pipeline_tag=text-generation&limit=1000&config=true)
returned 301 records in the 2026-12-31 survey. There were 45 distinct
declared architecture names and 52 records without a declared class
in the listing. The [full catalog](https://huggingface.co/api/models?author=nvidia&config=true&limit=1000)
returned 1138 records across pages and included multimodal variants.
Follow the next link until exhausted. These counts describe the
catalog, including quantizations and auxiliary models. They do not
count independently verified open-weight decoders.

1. Inspect the repository's config and the actual GGUF header.
   Record the model revision, layer pattern, normalization, attention,
   tokenizer, recurrent state, expert routing and weight formats.
2. Check both the [CPU registry](../nlp/quant_gguf_dispatch.go)
   and the [device registry](../nlp/gpu/gguf_dispatch.go). Check
   [planning](../nlp/gpu/memory_profile.go) separately. A registered
   name alone does not establish support for a tensor format.
3. Exercise independent prompt evaluation, split prefill, a forced
   next token and a restart at position zero. Compare all logits on
   a small fixture and use identical token IDs on a real model.
   Check the server's tokenizer and generation endpoints separately.

### Additional families to verify

- [Nemotron Mini](https://huggingface.co/nvidia/Nemotron-Mini-4B-Instruct/blob/main/config.json)
  uses the original transformer. [Nemotron-H 4B](https://huggingface.co/nvidia/Nemotron-H-4B-Base-8K/blob/main/config.json)
  and [Nano 9B v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/blob/main/config.json)
  are candidates for the dense hybrid path. Test each conversion.
- [Nemotron Flash](https://huggingface.co/nvidia/Nemotron-Flash-1B/blob/main/config.json)
  mixes DeltaNet and Mamba blocks. [Hymba](https://huggingface.co/nvidia/Hymba-1.5B-Base/blob/main/config.json),
  [NAS](https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1/blob/main/config.json)
  and [Puzzle](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16/blob/main/config.json)
  also require separate layout checks.
- [Dory](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/main/config.json),
  [Dory 2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/blob/main/config.json),
  [Sigma](https://huggingface.co/nvidia/Nemotron-Labs-Sigma-distill-spec-3B/blob/main/config.json)
  and [Diffusion](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B/blob/main/config.json)
  declare separate classes. The hybrid tests do not establish parity
  for their generation algorithms.
- [Bolt E4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16/blob/main/config.json)
  uses Gemma 4. Other NVIDIA releases derive from Llama, Mistral,
  Mixtral, Qwen, Phi, DeepSeek, GPT-OSS, Kimi, GLM and MiniMax.
  Verify each backbone and quantization independently, especially
  NVFP4 and FP8. Check multimodal projectors, draft heads, reward
  models and embedding models against their own interfaces.

## Reproduce Nano 4B on Apple Silicon

Use NVIDIA's [Nano 4B GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF/tree/ba223d14e45525f7fae81db77ea8cabeb2fc6c25).
The file `NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf` has SHA-256
`be5d9a656a51922f24f1f09a759cebb694e1f5d9728bf0ef9f8c972c5a0b5ef2`.

```sh
export MODEL=/path/to/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
GOAI_TEST_NEMOTRON_NANO_4B="$MODEL" go test ./nlp/gpu -run '^TestNemotronNano4BMetal$' -count=1 -v
go run ./cmd/gollama -m "$MODEL"
```

The embedded template selects `nemotron-h` for text chat. The
renderer supports system, user and assistant turns, thinking
on or off, truncation of past reasoning and [function calls](#nano-function-calls).
Both thinking settings returned
Paris for a one-word capital question via `/v1/chat/completions`.

The GGUF declares 1,048,576 positions. Each attention layer
stores eight 128-wide half-precision heads in separate key
and value buffers. At that length each buffer would need
2,147,483,648 bytes. The Metal allocator accepts at most
2,147,483,647 bytes. The automatic plan on a 32 GiB M2 Pro
selected 1,048,575 tokens with 16 KiB KV per token and
83.43 MiB of recurrent state. The working-set budget can
reduce that limit further. Startup at that capacity does
not verify long-context accuracy.

### Server benchmark

The parent `04990ebb0` rejected this checkpoint as an unsupported
architecture. Compare GoAI with llama.cpp build 10566
(`bb4caa754`) on a 19-core M2 Pro. Run GoAI, llama.cpp,
llama.cpp, GoAI with one slot and 2048 tokens of context.
Disable the prompt cache, speculation and projector. Disable
calibration in GoAI and use GPU offload and flash attention
in llama.cpp. Warm each process with 32 input tokens, then
make two sweeps over the five prompts in the test and
lengths 32, 128, 512 and 513. For longer prompts cycle the
token IDs of the following text including a trailing space.

```text
The quick brown fox jumps over the lazy dog. Explain how to count the words in the following sentence.
```

Use identical input IDs, eight greedy outputs, repetition
penalty one and ignored EOS. Check zero cached rows. Stream
HTTP completions and measure time to first nonempty text.
Compute decode rate from the seven subsequent intervals.
Medians below cover four requests per server and input length.

| Input tokens | GoAI first text (ms) | llama.cpp first text (ms) | GoAI decode (tok/s) | llama.cpp decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 127.58 | 166.32 | 54.44 | 39.39 |
| 128 | 267.66 | 368.67 | 54.83 | 39.09 |
| 512 | 883.53 | 1233.85 | 54.72 | 39.29 |
| 513 | 899.85 | 1234.00 | 54.73 | 39.27 |

All 36 paired completions agreed in full text. The 513-token
case crosses the 512-row prefill boundary. The five short
prompts also matched pure Go CPU generation. The CPU reference
and llama.cpp tokenizer agreed on the five input ID sequences.

### Nano function calls

Send OpenAI-style functions to `/v1/chat/completions`. The client
executes the chosen function and sends its result back using
the generated call ID. The server buffers tool-enabled replies
until parsing completes, including when streaming is requested.

```json
{
  "model": "matrix",
  "messages": [
    {"role": "user", "content": "Use get_weather to get the current weather in Paris in C. Call the tool now."}
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Get the current weather for a city.",
      "parameters": {
        "type": "object",
        "properties": {
          "city": {"type": "string", "description": "City name"},
          "unit": {"type": "string", "enum": ["C", "F"]}
        },
        "required": ["city", "unit"]
      }
    }
  }],
  "chat_template_kwargs": {"enable_thinking": false},
  "temperature": 0,
  "repeat_penalty": 1,
  "max_tokens": 256
}
```

Launch with `-m "$MODEL" --alias matrix -c 2048 --calibrate off`
to reproduce the test. The parent `3fd26d844` rejected the
declaration with HTTP 400. Across two launches of Nano 4B
Q4_K_M on M2 Pro, all four streaming and thinking combinations
returned `get_weather`
with `{"city":"Paris","unit":"C"}` in both runs. In each launch a follow-up
with a mock result of 18 °C produced an answer containing 18.
No weather service was contacted.

For the library, use `nlp.WithChatTools`, `nlp.ParseToolCalls`
and `nlp.ToolCallGrammar("nemotron-h")`. Pass the same declarations
to the parser so numeric-looking strings retain their type.
The renderer preserves property order, serializes nested values
as JSON and groups consecutive tool results into one user turn.
Granite 4.2 still uses its text-only renderer.

```sh
go test ./nlp ./nlp/serve -run 'TestNemotronTool|TestToolCallGrammar' -count=1
go test ./nlp -run '^$' -bench '^BenchmarkNemotronToolHistory$' -benchmem -count=3
```

The prompt fixture is a byte comparison against the checkpoint's
Jinja output with ordered JSON members and literal Unicode. It
includes two declarations, parallel calls, typed arguments, two
results and a subsequent user turn. On M2 Pro the initial schema
renderer took 19.35 µs and 275 allocations per render. Reusing
the decoder within a request, retaining spans of the input and
reserving prompt capacity took 9.85 µs and 158 allocations
(median of three runs). These timings exclude inference.

## Mini 4B transformer prefill

Use the [Mini 4B Instruct Q4_K_M release](https://huggingface.co/bartowski/Nemotron-Mini-4B-Instruct-GGUF/tree/fb49cde090c86092d89905bea2ffc41c23c2615e)
with SHA-256 `2bf02846dbd45e9580b9338b90505fb54e00d185713d4b7f06699e2d5d298e48`.
The original transformer has 24 query heads, eight KV heads and 64
rotary channels per 128-wide head. Metal uses 128 KiB of FP16 KV per
token across 32 layers. Keep the mapping open until the decoder closes.
The embedded template selects `nemotron` for text chat. Tool calls,
scaled RoPE and projection biases are unsupported here.

```sh
export GOAI_TEST_NEMOTRON_MINI_4B=/path/to/Nemotron-Mini-4B-Instruct-Q4_K_M.gguf
CGO_ENABLED=0 go test ./nlp -run '^$' -bench '^BenchmarkNemotronMiniPrefill$' -benchtime=1x -count=3
go test ./nlp/gpu -run '^TestNemotronMini4BMetal$' -count=1 -v
```

On M2 Pro with Go 1.27.5, compare CPU `Generate(prompt, 1, Greedy())`
with the old token loop using the same mapped weights. Exclude loading,
warm with five tokens, alternate 32 and 128 rows three times per process
and repeat in reverse binary order. Medians include sampling. The new
path also skips decoding the last emitted token.

| Prompt tokens | Serial median | Chunked median | Speedup |
| --- | ---: | ---: | ---: |
| 32 | 3187 ms | 863 ms | 3.69× |
| 128 | 11248.5 ms | 1721 ms | 6.54× |

The first tokens stayed 3 (EOS) and 3238 respectively. For 16 to 512
rows a single causal pass saves rotated keys and raw values. Only the
last prompt row needs the 256,000-way projection. Longer inputs append
chunks at their absolute positions. This measurement used the original 16-row
cutoff. See [short Mini CPU batches](#short-mini-cpu-batches) for the revised dispatch. Mapped lookup also avoids a 3,145,728,000-byte
float32 embedding allocation. The typed `QuantNemotronFromGGUF`
constructor still expands the table for callers that access `TokEmb`.

For the server comparison use one slot, context 2048, eight greedy
tokens, repeat penalty one, EOS suppressed and no speculation or prompt
reuse. Warm once with 32 rows. Run GoAI, llama-server 10566, then both
in reverse order, with two repetitions per process. Disable GoAI
calibration and use full Metal offload with flash attention on llama-server.
Measure from HTTP submission to first nonempty streamed text on identical
token arrays and require zero cached tokens in usage.

| Prompt tokens | GoAI median | llama-server median |
| --- | ---: | ---: |
| 32 | 73.82 ms | 58.67 ms |
| 128 | 190.73 ms | 170.35 ms |
| 512 | 717.70 ms | 622.15 ms |
| 513 | 626.44 ms | 635.37 ms |

The 512-row slowdown merits separate profiling. Four observations per
length provide limited evidence for the small difference at 513.
Both servers agreed on all 72 generated IDs and all completion bytes
across these four lengths and five short prompts. Verify IDs with
`/completion` and `return_tokens`. CPU greedy generation agreed on
the five short prompts with EOS enabled. Standalone SentencePiece
decoding strips a dummy space. Raw unconstrained completions must
preserve the space between the prompt and the first generated word.

### Short Mini CPU batches

The original 16-token threshold predates partial M2 projection
tiles. On M2, both standard and SIMD builds now batch from eight
inputs. Other devices keep the previous
threshold. In the serial path, append each token to the KV cache
and skip the final norm and vocabulary projection until the
last token. The public single-token decoder still returns logits.

Screen every length from 2 through 15 on Mini 4B Instruct Q4_K_M.
In the standard build, separate decode with unused projections
removed took 392 and 389 ms at seven tokens versus 486 and
449 ms for batching. At eight tokens those results reversed,
446 and 447 ms versus 316 and 285 ms.

A two-row SIMD threshold passed the single-step check but
changed the seventh output token after seven input tokens from
the German sentence below. Retain the eight-row threshold in
both builds. A separate continuation sweep compared the SIMD
revision with the parent on the following SentencePiece inputs.

```text
Explain photosynthesis in simple terms.
Write a Go function that counts words.
Paris is the capital of
What is 15 plus 27?
Der schnelle braune Fuchs springt über den Zaun.
```

Cycle each token array to lengths 2, 4, 7 and 8 through 15.
Generate eight greedy tokens per request. All 440 output IDs
matched across 55 requests. The checkpoint test keeps the
German case at lengths 7, 8 and 15 and compares all scores
for the word-count prompt at lengths 1 through 17.
Synthetic cache tests include 514, 520 and 527 tokens to cover
short tails after 512 positions.

Compare with `0a1b85ef8` on M2 Pro, Go 1.27.5, cgo enabled and
12 logical CPUs. Use SentencePiece to tokenize the word-count
prompt above, repeat IDs to length and warm with three tokens.
Time one greedy output per request. Follow the
[monitored CPU protocol](#short-cpu-comparison) twice for SIMD
and run parent,
revision, revision, parent for the standard build. Use llama.cpp
build 10566 with eight CPU threads and identical input IDs.
The table gives median milliseconds over four processes per
SIMD or llama.cpp column and two per standard column.

| Input | Standard parent | Standard revised | SIMD parent | SIMD revised | llama.cpp | SIMD speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 135.5 | 118 | 123.5 | 113 | 38 | 1.09× |
| 3 | 213.5 | 163 | 188 | 169 | 53 | 1.11× |
| 4 | 258.5 | 214.5 | 249 | 218.5 | 51.5 | 1.14× |
| 7 | 451 | 370.5 | 435 | 375.5 | 98 | 1.16× |
| 8 | 511.5 | 284 | 512 | 149 | 86 | 3.44× |
| 12 | 752.5 | 443 | 749.5 | 152.5 | 120 | 4.91× |
| 15 | 941 | 574.5 | 960 | 161.5 | 166.5 | 5.94× |
| 16 | 327 | 314.5 | 170 | 163.5 | 160 | 1.04× |
| 32 | 485 | 469 | 175 | 168 | 294 | 1.04× |

The 16- and 32-token controls use the same path on both revisions.
The 4% differences give a sense of measurement noise. llama.cpp
led through 12 inputs. At 15 and 16 the SIMD and llama.cpp
medians differed by less than 4%. All timed top tokens matched.
With the environment variable above, run
`TestNemotronMiniCPUShortPrompts` with and without
`GOEXPERIMENT=simd`. All 34 greedy winners matched serial
decode. Maximum softmax total variation over the full vocabulary
was below 0.000839.

### Partial Metal tiles on Mini 4B

At `e08149ee3`, tracing the single-stream decoder showed that a
512-token request projected 511 prompt rows and reserved the last
token for sampling. With 513 tokens the projection ran on 512 rows.
The mixed-precision Metal Performance Shaders (MPS) path needs
complete 64-row groups. A remainder previously sent the entire
uncached product to the direct quantized kernels.

On M2 Pro, reuse the bounded row-major FP16 expansion for complete
groups of a 257–511 row projection and read the remaining 1–63 rows
directly from Q4_K or Q6_K weights. This uses up to 64 MiB of
temporary expansion storage per command buffer and leaves the
persistent weight cache untouched. Larger weights keep the fallback.
Widening the direct slices alone saved about 5% at 512 tokens.
Lowering the transposed expansion threshold alone saved less than 1%.

Repeat the single-slot server protocol above on the same M2 Pro.
Warm each process with 32 rows, cycle the token IDs from
`BenchmarkNemotronMiniPrefill`, and launch baseline, candidate,
candidate, baseline. These are medians of two observations per
version. The aligned 513-token control gives a sense of run variability.

| Prompt tokens | Baseline ms | Revised ms |
| --- | ---: | ---: |
| 258 | 412.4 | 383.7 |
| 320 | 448.7 | 427.6 |
| 384 | 534.4 | 508.1 |
| 420 | 614.6 | 534.0 |
| 450 | 660.9 | 560.3 |
| 480 | 670.1 | 592.1 |
| 500 | 710.4 | 615.1 |
| 512 | 710.8 | 626.6 |
| 513 | 626.7 | 618.0 |

For correctness, cycle three prompts about counting words, capitals
and right triangles. Use lengths 257, 258, 288, 320, 350, 384, 420,
448, 450, 480, 500, 512 and 513. With eight greedy tokens per request,
Mini 4B, Phi-4 Mini Instruct, Qwen3 4B Instruct 2507 and Granite 4.2
3B Q4_K_M matched the baseline on all 416 IDs and completion strings.
Mini also matched llama-server 10566 on all 104 IDs and strings.
These checks cover sampled outputs. MPS and the direct kernels can
round logits differently. Run the per-tile CPU comparison on M2 Pro
with `go test ./backend/metal -run '^TestMappedBatchProjectionCacheTail$' -v`.

### Single-slot Nemotron reuse

The single-slot adapter keeps a full KV history for the original
transformer. The scheduler can rewind to a common prefix when the next
prompt branches, even though the model cannot batch independent
streams. It keeps IDs only for consumed rows, including generated
tokens that were fed back into the decoder. On an exact repeat it
runs the final token again for sampling. A different first token,
an error or disabling reuse forces a fresh start.

The scheduler also uses cache-only prefill for single-slot prompt
chunks whose logits it would discard. That avoids the vocabulary
projection and readback. The public `Prefill` method still returns
a prediction. Recurrent and sliding-window models keep their own
rules for when a prefix is valid.

On M2 Pro, compare commit `3e712605b`, the revision and llama-server
10566 with the Mini 4B file and server settings above. Leave prompt
reuse enabled by default. Launch revision, baseline, llama-server,
then reverse the order. Warm each process with 32 tokens and reuse
disabled. Run each sequence twice per process. Report median
milliseconds to first nonempty streamed text over four observations.
Use the word-count IDs above and replace the final 32 tokens for
the branch with tokens cycled from the capitals prompt, omitting
its initial “The”. Run the original, its repeat, the branch, then
the branch with `cache_prompt=false`. The last request is the
cold control because servers may retain different prefixes between
lengths. Confirm zero cached tokens there. On the repeat and branch
the revision and llama-server reuse N−1 and N−32 rows respectively.
The baseline reports zero for both.

| Prompt tokens | Request | Baseline ms | Revised ms | llama-server ms |
| --- | --- | ---: | ---: | ---: |
| 320 | Repeat | 433.76 | 18.09 | 18.19 |
| 320 | Branch | 431.75 | 67.87 | 61.56 |
| 320 | Disabled | 432.51 | 412.49 | 393.56 |
| 384 | Repeat | 511.83 | 18.55 | 18.64 |
| 384 | Branch | 513.75 | 69.62 | 61.55 |
| 384 | Disabled | 513.35 | 491.86 | 474.91 |
| 512 | Repeat | 634.35 | 18.03 | 19.14 |
| 512 | Branch | 634.25 | 71.52 | 62.17 |
| 512 | Disabled | 632.46 | 605.27 | 625.70 |
| 1024 | Repeat | 1272.91 | 18.61 | 19.39 |
| 1024 | Branch | 1272.58 | 78.10 | 65.80 |
| 1024 | Disabled | 1272.94 | 1225.21 | 1275.68 |

All three servers returned the same completion text in this sweep.
In a separate native token comparison, cached and fresh generation
agreed on all 224 greedy IDs across the four lengths and suffixes
of 0, 1, 7, 32, 63, 64 and 127 tokens. Matrix and single-row
arithmetic can round differently. Check logits on the small fixture
and the scheduler's cache-only contract with
`go test ./nlp/gpu -run 'TestSingleMetalNemotronPromptBranch|TestSingleDecoderCacheOnlyPrefill'`.

### Batched Mini 4B on Metal

Use `gpu.ProfileGGUF` to check `Batchable` and
`gpu.NewBatchedMetalFromGGUF` for independent sequences. The
original Nemotron transformer supports binary16 KV with contiguous
slots or a paged pool on tier-2 Metal devices. Head widths 64, 96,
128 and 256 support batching. Smaller test fixtures with float32 KV
remain single-stream. The batched path excludes LoRA, CPU feed-forward
placement and quantized KV. The recurrent Nemotron-H models retain
their single-stream dispatch.

The M2 Pro results below use the Mini 4B Q4_K_M release above with
Go 1.27.5. For a fixed comparison, run the parent `2b23f9ea8` with
one slot and the new server with four. Use `--calibrate off` on both.
Run llama-server 10566 with four slots, `-ngl 999 -fa on`. All use
`-c 2048 --spec-type none --no-cache-prompt` without a projector.
These prompts fit each server's context even when it is split across
four slots.

Synchronize the clients before sending native `/completion` requests
with 24 greedy tokens, repeat penalty one, EOS suppressed and
`return_tokens` enabled. The short prompts are “The capital of France
is”, “The first five prime numbers are”, “Water freezes at” and
“Once upon a time”. For mixed lengths, take 32, 65, 113 and 128 IDs
from the word-count sequence above starting at offsets 0, 1, 2 and
3 respectively. Use the first N prompts for N clients. Warm both
workloads at four clients. Run two rounds per process in parent,
revision, llama-server order and repeat in reverse. Each cell reports
median aggregate generated tokens/s over four bursts, including prompt
time and queuing.

| Clients | Inputs | Parent | Revision | llama-server |
| ---: | --- | ---: | ---: | ---: |
| 1 | Short | 61.06 | 60.76 | 58.72 |
| 1 | Mixed set | 56.64 | 56.27 | 56.89 |
| 2 | Short | 61.34 | 89.45 | 56.99 |
| 2 | Mixed set | 54.33 | 74.21 | 51.23 |
| 4 | Short | 60.62 | 171.19 | 98.25 |
| 4 | Mixed set | 49.08 | 91.33 | 67.98 |

All 1,344 timed output IDs per server matched by prompt. The largest
absolute logit error against CPU was 0.000405 on a two-layer synthetic
model with three query heads per KV head. Both layouts passed with
slot order reversed on each step. A separate four-slot Mini run
matched fresh generation on 28 cached requests with suffix lengths
from zero through 127.

Two automatic launches chose 16 slots and 4,096 tokens per request,
with 65,536 tokens of shared KV capacity. Four-client throughput
reached 171.82 and 93.73 tokens/s for the short and mixed sets.
Both calibrations were provisional and cost about 16.5 seconds per
launch, excluded from throughput. The standalone weight-cache pilot
saved time at 320 prompt tokens but slowed some shorter inputs. The server
keeps the existing measured cache policy.

```sh
go test ./nlp/gpu -run 'TestBatchedNemotronMetal|TestMetalContiguousLimitAcrossSlots' -v
go run ./cmd/gollama -m "$GOAI_TEST_NEMOTRON_MINI_4B" -np 4 -c 2048 --calibrate off
```

## Nemotron-H prompt checkpoints

On single-slot Metal, generating several tokens advances Mamba-2
past the original prompt. To resume, the scheduler saves one
device-side checkpoint just before sampling the last prompt token.
It contains the state matrices and the active convolution history.
The two history buffers alternate once per chunk. Select the live
buffer at each copy because the number of tokens does not identify it.
The attention KV for the matching prefix remains in the slot.

A repeat, an edit of only the final token or an extension can reuse
the saved prefix. A match with the live state can be longer.
Long prompts also support [edits within the last 64 tokens](#nemotron-h-suffix-edits)
and [earlier edits](#periodic-nemotron-h-checkpoints).
An edit before every available checkpoint requires a fresh pass. A failed restore falls back to position zero.
Disable snapshots with `--ctx-checkpoints 0` or `--cache-ram 0`.
A request with `cache_prompt=false` bypasses reuse.

| Checkpoint | Live state bytes | Bytes per snapshot |
| --- | ---: | ---: |
| Nano 4B Q4_K_M | 87,478,272 | 85,026,816 |
| Lightning 30B-A3B Q4_0 | 51,625,984 | 49,930,240 |

The memory planner reserves one snapshot, a second for model contexts
of at least 256 tokens and one more at each of 640 and 1,152 tokens.
The scheduler allocates them on demand within the prompt cache budget.
A snapshot above the signed 32-bit Metal allocation limit is skipped.

### Reproduce the timing comparison

Use the [Nano checkpoint](#reproduce-nano-4b-on-apple-silicon)
and [Lightning checkpoint](perf-notes-gguf-coverage.md#nemotron-h-hybrid-text-decoding)
on M2 Pro. Run one slot at context 2048 with speculation, calibration
and projector disabled. Keep prompt reuse enabled. Cycle the IDs of
the word-count prompt from the Nano benchmark and request eight
greedy tokens per call with EOS suppressed and repeat penalty one.
Run the original prompt, a repeat, the same prompt with its final
ID replaced by the second ID of “The capital of France is Paris.”
and the edited prompt with caching disabled. Check cached tokens
in the usage response. Measure HTTP time to first nonempty text.

For Nano, launch parent `b2f5ddfe1`, revision and llama-server
10566, then reverse the order. For Lightning, run revision, parent,
parent, revision. Each process runs two sweeps after an uncached
warmup. These are medians of four requests per configuration, in
milliseconds to first nonempty text.

| Model | Tokens | Request | Parent | Revision | llama-server |
| --- | ---: | --- | ---: | ---: | ---: |
| Nano | 32 | Repeat | 125.00 | 20.86 | 67.32 |
| Nano | 128 | Repeat | 262.10 | 20.54 | 66.99 |
| Nano | 512 | Repeat | 861.26 | 20.55 | 67.15 |
| Nano | 1024 | Repeat | 1748.78 | 20.45 | 67.51 |
| Nano | 1024 | Last ID changed | 1742.50 | 20.37 | 67.86 |
| Nano | 1024 | Cache disabled | 1741.95 | 1747.77 | 2409.17 |
| Lightning | 32 | Repeat | 185.00 | 20.74 | — |
| Lightning | 128 | Repeat | 286.68 | 21.42 | — |
| Lightning | 256 | Repeat | 457.38 | 21.30 | — |
| Lightning | 256 | Last ID changed | 454.75 | 21.19 | — |
| Lightning | 256 | Cache disabled | 456.30 | 453.63 | — |

The revision reused N−1 rows on repeats and last-ID edits. The
parent reused zero and llama-server reused N−4. The comparison
includes these differences in cache policy. The first 512-token
Nano pass including the save took 869.00 ms versus 863.22 ms on
the parent. The 1,024-token repeat completed all eight tokens in
147.08 ms versus 1,875.29 ms on the parent. The gain depends on
prefix reuse.

Completion text agreed across configurations for all 192 Nano and
96 Lightning requests. A separate Nano run checked eight greedy IDs
against fresh generation at 33, 128, 513 and 1,024 input tokens.
Repeats, final-token edits and seven-token extensions hit the saved
prefix. Changing the last eight tokens forced fresh prefill.
All 128 output IDs matched. Run the synthetic dense and routed
checks, including failed saves and restores, with
`go test ./nlp/gpu -run 'TestNemotronH(PromptCheckpoint|CheckpointFailure)' -v`.

### Nemotron-H suffix edits

For prompts of at least 256 tokens, the single-slot Metal adapter
can retain a second state 64 tokens before the end. This leaves a
short suffix to evaluate and skips at least 192 input rows. The
Mamba-2 scan writes the state directly from registers. The convolution
kernel saves the corresponding input history, including any rows
from the preceding chunk. Attention keeps its existing KV. No extra
matrix pass is required to create the checkpoint.

The original checkpoint still covers a final-token edit. On a
rewind the decoder discards later checkpoints before overwriting
their KV rows. With `--ctx-checkpoints 1` or insufficient cache space
for two snapshots, only the original checkpoint is saved. The second
snapshot costs another 81.1 MiB on Nano and 47.6 MiB on Lightning.

Use the same single-slot setup as above with parent `cbf895409`.
Prime each length with the word-count IDs. Replace the final 1, 32,
64, 8 and 128 IDs in that order, each time starting from the original
prompt and cycling the capitals IDs without the initial “The”.
Finish with the original prompt and reuse disabled. Launch parent,
revision, llama-server 10566, then reverse the order. For Lightning
compare the two GoAI versions only. These are medians of two runs
in milliseconds to first nonempty text.

| Model | Input | Changed IDs | Parent | Revision | llama-server |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano | 256 | 32 | 473.88 | 191.54 | 646.90 |
| Nano | 577 | 32 | 1047.43 | 187.64 | 854.18 |
| Nano | 1024 | 1 | 21.04 | 21.05 | 70.97 |
| Nano | 1024 | 8 | 1785.96 | 181.08 | 1244.40 |
| Nano | 1024 | 32 | 1747.82 | 181.54 | 2270.44 |
| Nano | 1024 | 64 | 1761.16 | 181.22 | 1245.78 |
| Nano | 1024 | 128 | 1771.14 | 1763.88 | 1244.69 |
| Lightning | 256 | 32 | 466.27 | 353.44 | — |
| Lightning | 513 | 32 | 800.79 | 352.43 | — |

Cache policies differ. On the 1,024-token Nano prompt, GoAI reused
960 rows for the 8-, 32- and 64-token edits. llama-server reported
508, 61 and 508 respectively. For 128 changed IDs, GoAI restarted
while llama-server still reused 508. The initial GoAI pass at
1,024 tokens went from 1,753.50 to 1,762.26 ms. This optimization
targets follow-up latency. All 126 Nano and 56 Lightning streamed
responses agreed by workload.

```sh
go test ./backend/metal -run '^TestMetalMamba2ChunkMixer$' -v
go test ./nlp/gpu -run '^TestNemotronHBranchCheckpoint$' -v
```

For a separate native token check, use 255, 256, 576, 577 and
1,024 input tokens and replace the last 1, 32, 8, 64 or 65 IDs.
Compare each cached response to a fresh pass with reuse disabled.
All 400 greedy output IDs matched across Nano and Lightning.
At 577 tokens, the saved state lands one row into the second
512-row chunk, so the convolution must read the preceding history.

### Periodic Nemotron-H checkpoints

For longer prompts the scheduler can save two more recurrent states.
It retains the most recent eligible interval boundaries at least
128 rows before the end. The default interval is 512 tokens.
Larger values of `--checkpoint-min-step` increase that spacing.
The Metal scan captures at most one state per chunk, so the interval
cannot be smaller than 512. The 64-token suffix state takes priority
if a resumed chunk contains both positions.

For a 1,792-token prompt, the default plan can keep positions 1,024,
1,536, 1,728 and 1,791. An edit starting at 1,100 restores position
1,024 and invalidates later states before the attention rows change.
An edit starting at 900 requires a fresh pass. The scheduler skips
earlier boundaries that the same prefill would evict.

The two additional states together cost up to 162.2 MiB on Nano
or 95.2 MiB on Lightning. Use `--ctx-checkpoints 2` to retain only
the two suffix states. A smaller `--cache-ram` budget also removes
periodic states first. The planner reserves the model maximum
even when the active request needs fewer snapshots.

#### Measuring earlier edits

Use parent `b85915ca9` and the single-slot M2 Pro setup from
[Nemotron-H suffix edits](#nemotron-h-suffix-edits). Test lengths
768, 1,536 and 1,792 in order. Verify the input length before
submitting each request. Prime the word-count prompt, then replace
its last 128, 512 and 768 IDs in that order. Finish each length
with the original prompt and reuse disabled. Request eight greedy
tokens with EOS suppressed. Each process runs one sweep. Run parent,
revision, llama-server 10566 and then reverse the order for Nano.
For Lightning run revision, parent, parent, revision.

| Model | Input | Changed IDs | Reused rows in revision | Parent ms | Revision ms | llama-server ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nano | 768 | 128 | 512 | 1365.49 | 488.70 | 1241.02 |
| Nano | 768 | 512 | 0 | 1363.55 | 1374.08 | 1266.32 |
| Nano | 1536 | 512 | 1024 | 2655.95 | 892.11 | 1252.07 |
| Nano | 1792 | 128 | 1536 | 3153.74 | 497.89 | 675.04 |
| Nano | 1792 | 512 | 1024 | 3152.21 | 1402.19 | 1856.41 |
| Nano | 1792 | 768 | 1024 | 3154.46 | 1396.78 | 1857.63 |
| Lightning | 1536 | 512 | 1024 | 2295.67 | 794.21 | — |
| Lightning | 1792 | 128 | 1536 | 2720.65 | 467.88 | — |
| Lightning | 1792 | 512 | 1024 | 2713.37 | 1212.21 | — |
| Lightning | 1792 | 768 | 1024 | 2701.13 | 1202.98 | — |

Times are medians of two observations to first nonempty text.
The parent reused no rows on these edits. At 1,792 tokens llama-server
reused 1,532, 1,020 and 1,020 rows respectively. It also retained
1,532 rows on the initial request at this length, so compare the
first pass only between the two GoAI versions. Nano took 3,156.80 ms
on the parent and 3,169.67 ms on the revision. The corresponding
Lightning values were 2,684.73 and 2,677.31 ms.

```sh
go test ./nlp/gpu -run 'TestNemotronHCheckpointCuts|TestNemotronHPeriodicCheckpoints' -v
```

All 90 Nano and 60 Lightning streamed completions agreed by workload.
A separate native comparison covered 639, 640, 1,536 and 1,792 input
tokens with edits of 1, 64, 128, 512 and, where possible, 768 tokens.
All 288 greedy IDs matched fresh generation. The 639 and 640 cases
straddle the first periodic checkpoint.

## Nemotron-H CPU prefill

The mapped model evaluates routed CPU prompts in chunks of up to
512 tokens. Dense CPU uses up to 256 and CPUQ8K up to 128. CPU batches
the sampling row with the rest of the final chunk when it has at
least four rows, or two with M2 SIMD. Only the last row reaches
the vocabulary projection. CPUQ8K keeps a separate sampling step.
Chunking bounds temporary activation storage as context grows.
Other backends keep their previous single-row path.

The Mamba-2 projections operate on a whole chunk. The scan carries
the active convolution history and each head's state into the next
chunk. It accumulates the readout as each state row is updated,
in ascending state-channel order. Attention appends the chunk's
keys and values and masks future tokens. For routed blocks, gather
rows by expert, project each nonempty group, then accumulate in
each token's original top-k order.

To check the boundary, compare full logits and KV against serial
decoding at every row of the dense and routed fixtures. Include a
short initial chunk, a full 256- or 512-row chunk and a final single row.
Run the checkpoint check separately on the [Nano](#reproduce-nano-4b-on-apple-silicon)
and [Lightning](perf-notes-gguf-coverage.md#nemotron-h-hybrid-text-decoding)
GGUF files. It compares all 131,072 vocabulary entries at prompt
lengths 2, 3, 4, 8, 15, 16, 17, 32, 64 and 130 with the serial decoder
on the same backend.
Checkpoints with sufficient context also run at 514 tokens.

```sh
export GOAI_TEST_NEMOTRON_H_CPU=/path/to/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf
go test ./nlp -run '^TestNemotronH(ChunkedCPU|CPUCheckpoint)$' -count=1 -v
CGO_ENABLED=0 go test ./nlp -run '^$' -bench '^BenchmarkNemotronHCPUGeneration$' -benchtime=1x -count=2
```

### CPU timing protocol

On a 12-core M2 Pro with Go 1.27.5, build the serial parent
`1f9edabf5` and the revision with `CGO_ENABLED=0` and the ordinary
CPU backend. Load each GGUF once per process. Cycle the word-count
prompt above, warm with three tokens and time `Generate` for one
greedy output, including state allocation and sampling. Use fresh
state for every request. Run revision, parent, parent, revision.
The table reports median milliseconds over two processes per
version. These are CPU library measurements. The Metal server
runs a separate decoder.

| Input tokens | Nano parent | Nano revised | Lightning parent | Lightning revised |
| --- | ---: | ---: | ---: | ---: |
| 2 | 636.5 | 700.0 | 565.5 | 524.0 |
| 3 | 932.5 | 940.0 | 934.0 | 814.0 |
| 4 | 1244.0 | 1016.5 | 1194.0 | 1121.5 |
| 8 | 2462.5 | 1707.5 | 2548.0 | 1836.5 |
| 16 | 5184.0 | 2038.5 | 4888.5 | 2839.5 |
| 32 | 9895.5 | 1377.0 | 9118.5 | 3464.5 |
| 64 | 20222.0 | 2005.0 | 19033.5 | 5270.0 |
| 128 | 40449.5 | 2917.5 | 36026.0 | 7137.5 |

The largest gains came from processing more prompt rows per weight
read. Two input tokens leave only one row before the sampling step.
That control used the same single-row computations and ran slower on
Nano in this sweep. All sampled IDs matched at each input length.
For a separate Nano comparison at 128 tokens, reading the recurrent
state in a second pass took 3,225 ms versus 2,906.5 ms when accumulating
the readout during the update.

The full-distribution checks on CPU and CPUQ8K agreed with serial
decoding on all 16 top tokens. Minimum cosine was 0.9997296 and
maximum softmax total variation was 0.004038 rounded up. Both
extremes occurred on Nano with CPUQ8K. Use a separate process
for each checkpoint to avoid overlapping model allocations.

The Lightning Metal kernels were also profiled before changing
the CPU path. A vectorized transpose
trial took 840 ms on a 512-row prefill versus 753 ms on the parent.
Four register layouts and two larger threadgroups produced no
comparable improvement in the Q8 projection benchmark. Those
experimental Metal changes were discarded.

## Nano Q5 projections

The Nano 4B Q4_K_M file includes Q5_0 projections. A Go CPU profile
of one input token and 24 generated tokens attributed 45.3% of samples
to scalar Q5 unpacking and 25.7% to the surrounding dot loop. With
128 input tokens and one generated token, unpacking accounted for
13.0%. The same kernel change therefore has different limits in the
two workloads.

On arm64, expand the four high-bit bytes with NEON table lookups.
Each clear bit contributes a signed upper nibble of 0xf. This lets
Q5_0 reuse the Q8 signed-byte conversion. Single-row projections
with eight aligned outputs at a time also share activation loads.
Each SIMD lane accumulates a separate column in ascending feature
order with float64 arithmetic. The largest tile uses 256 KiB of
pooled scratch per worker.

Run the checkpoint check above with the CPU backend and compare the
following benchmark on both revisions with the same test file.

```sh
CGO_ENABLED=0 go test ./format/gguf -run 'Q50|LegacyQ5' \
  -bench '^BenchmarkQ50Projection$' -benchtime=300ms -count=5
```

The synthetic projection had 2,048 outputs and 2,688 features.
Median times over five runs on M2 Pro with Go 1.27.5, 12 logical
CPUs and cgo disabled are in microseconds.

| Input rows | Parent | Revised | Speedup |
| --- | --- | --- | --- |
| 1 | 954.5 | 353.1 | 2.70× |
| 16 | 1759.6 | 1454.6 | 1.21× |
| 128 | 3840.1 | 3440.7 | 1.12× |

For the end-to-end comparison on the same host, each process
loaded the checkpoint once and warmed up with three
input tokens. Use the same repeated prompt as the CPU test above.
Time greedy generation in the order shown, with the parent
(`9aabc49de`) first and last and the candidate twice in between.
The one-output rows include sampling and the final decode step.

| Input | Output | Parent ms (two runs) | Revised ms (two runs) | Ratio of means |
| --- | --- | --- | --- | --- |
| 1 | 24 | 9514, 7593 | 3538, 3363 | 2.48× |
| 8 | 1 | 1906, 1523 | 1268, 1270 | 1.35× |
| 16 | 1 | 2569, 1974 | 1731, 1715 | 1.32× |
| 32 | 1 | 1693, 1547 | 1197, 1091 | 1.42× |
| 64 | 1 | 2204, 2098 | 1828, 1776 | 1.19× |
| 128 | 1 | 2935, 2903 | 2567, 2555 | 1.14× |

All greedy token IDs matched. The CPU checkpoint test measured
maximum softmax total variation below 0.00000065 against serial
decoding at 16, 32, 64 and 130 tokens. The unpacker matched the
scalar decoder bit for bit over every half scale pattern.

Two earlier sweeps overlapped other tests. One showed a 14% increase
in mean latency at 16 input tokens. We repeated the complete sequence
above while sampling for competing test processes every second.
The small sample and variation in parent timings limit precision.

## Lightning Q4 projections

Lightning 30B-A3B Q4_0 used a fused scalar loop for single inputs
and scalar unpacking for batches. In a combined CPU profile of six
generated tokens and 32- and 128-token prompts, those loops took
18.3% and 15.6% of samples respectively. The ordered eight-column
kernel from Nano can consume Q4_0 weights after centering each
nibble by eight. This trades an intermediate scratch write for
parallel dot products without changing their summation order.

On M2 Pro with Go 1.27.5, 12 logical CPUs and cgo disabled, compare
`5bf9dc08c` with the revised code. Use the same prompt and warmup
as [Nano](#nano-q5-projections), with one process per repetition
in parent, revised, revised, parent order. Times include greedy
sampling. Each row gives the elapsed milliseconds for both runs.

| Input | Output | Parent ms | Revised ms | Ratio of means |
| --- | --- | --- | --- | --- |
| 1 | 12 | 3809, 3144 | 1497, 1507 | 2.31× |
| 16 | 1 | 3328, 2841 | 2015, 2192 | 1.47× |
| 32 | 1 | 3991, 3527 | 2557, 2960 | 1.36× |
| 64 | 1 | 5706, 6401 | 4461, 4318 | 1.38× |
| 128 | 1 | 7081, 7336 | 6731, 6143 | 1.12× |

All greedy token IDs matched. The maximum softmax total variation
against serial CPU decoding was below 0.00000081 across 16, 32, 64
and 130 input tokens. A separate trial added the four-by-four
short projection path for Q4_0. It took 2734 versus 2509 ms at
32 tokens and 6286 versus 6189 ms at 128. A single pair gives
little evidence of a benefit, so dispatch for those batches stays
unchanged.

For the isolated 768-output, 2048-feature projection, run
`BenchmarkQ40Projection` with cgo disabled, 300 ms per shape
and five repetitions per version. Median microseconds for 1, 3,
8, 16 and 128 inputs changed from 314, 402, 377, 490 and 1235
to 123, 409, 344, 438 and 1179. Three inputs showed a small
slowdown. The single-row case kept 29 allocations per call,
with median allocated bytes increasing from 4080 to 5261.

## Lightning CPU scheduling

With a 128-row limit, a 512-token request can visit the same
expert bank four times before sampling. The first chunk sweep on
Lightning 30B-A3B Q4_0 measured 23.82, 17.88 and 11.41 seconds
at limits of 128, 256 and 512 rows. These single observations
guided a separate comparison with a fixed 512-row limit.

At that limit, running experts serially took 11.14 and 11.39 seconds.
Scheduling independent expert ranges concurrently took 8.80 and
8.85 seconds. The final implementation caps the group count at 12
because each projection can launch its own workers. Each group
allocates space for its largest route list. Workers write disjoint
output slots and the caller sums them in the original top-k order.
Single-token decode remains serial across experts.

Use the CPU timing protocol above with Go 1.27.5, 12 logical CPUs,
the same checkpoint and a three-token warmup. Run the parent
(`9e52a4ccd`), candidate, candidate and parent in separate processes.
Time one greedy output per request. Report both runs in milliseconds.

| Input | Parent ms | Revised ms | Ratio of means |
| --- | --- | --- | --- |
| 32 | 2881, 2532 | 1957, 1956 | 1.38× |
| 128 | 6057, 5886 | 4252, 4252 | 1.40× |
| 192 | 10727, 10561 | 4954, 5675 | 2.00× |
| 512 | 22557, 26817 | 8568, 9122 | 2.79× |

All sampled IDs matched. The larger working set costs memory.
Across each process's four requests, macOS `/usr/bin/time -l`
reported peak footprints of 415 and 420 MB on the parent and
603 and 597 MB on the revision. Maximum resident set size, which
includes mapped model pages, rose from 13.93 to 14.11 GB.
These measurements cover CPU generation on this model and host.

At 514 tokens the CPU checkpoint test consumed 512 prompt rows,
one additional row and the sampling token. The winner matched the
serial decoder and full-vocabulary softmax total variation was
6.41 × 10⁻¹⁰ rounded up.

## M2 panel packing

After Q5_0 unpacking was vectorized, a Nano CPU profile combining
128 and 512 input tokens attributed 45.7% of samples to the FP64
matrix kernel and 23.5% directly to its weight packing callback.
The scalar packer wrote a single double every 256 bytes. Decode
32 rows together, transpose four features at a time with NEON
and widen the values to FP64. Separate adjacent source rows by
16 extra floats. Leave the feature reduction order unchanged.

For 32 rows of 4096 features the scalar transpose took 131.88 µs.
The vector transpose took 38.43 µs with contiguous source rows and
21.35 µs with padding. At 2688 features the same three medians
were 84.34, 14.93 and 13.89 µs. The sweep used three 100 ms runs
with the source already decoded. The largest temporary weight
buffer now holds 32 rows of 16384 features plus padding, just
over 2 MiB per active packing worker.

```sh
CGO_ENABLED=0 go test ./internal/bf16amx -run TestDequantizedPartialTile \
  -bench BenchmarkDequantizedPanel -benchtime=100ms -count=3
CGO_ENABLED=0 go test ./format/gguf -run TestKQuantAMXPrefillMatchesPortable
```

A 16-token prompt leaves only 15 rows before the sampling step.
On physical M2 machines, large eligible dequantized projections
can use a partial 16-row tile from four rows onward. The existing
small expert path remains in place. Compare against `5bd755b45`
using Nano 4B Q4_K_M on M2 Pro with Go 1.27.5 and cgo disabled.

Use the repeated word-count input above. Warm each process with
three tokens. Run parent, revision, llama.cpp twice, revision and
parent. GoAI used 12 logical CPUs in this sequence. Sample for
compilers, other benchmark jobs and test processes once per second.
An earlier run overlapped compilation and included a 5368 ms
outlier at 32 tokens on the revision. The repeat below had no
detected overlap. Time one greedy output including state creation.
Both observations are in milliseconds.

| Input | Parent | Revision | Ratio of means |
| --- | --- | --- | --- |
| 4 | 843, 697 | 704, 715 | 1.09× |
| 5 | 1052, 810 | 552, 559 | 1.68× |
| 8 | 1501, 1250 | 676, 668 | 2.05× |
| 12 | 1115, 1131 | 672, 663 | 1.68× |
| 16 | 1654, 1659 | 838, 838 | 1.98× |
| 17 | 882, 834 | 629, 615 | 1.38× |
| 32 | 1258, 1068 | 928, 879 | 1.29× |
| 128 | 2564, 2494 | 2215, 2157 | 1.16× |
| 512 | 9576, 9587 | 8392, 8229 | 1.15× |

Four inputs are below the new dispatch threshold and serve as
a noise control. Peak process footprints measured by macOS
`/usr/bin/time -l` were 659 and 807 MB on the parent and 696
and 698 MB on the revision.

For correctness, compare all scores passed to the sampler on
Pythia 70M Q8_0, Mamba 370M Q8_0, LFM2.5 1.2B, Gemma 3 1B,
Qwen3.5 2B and Nano 4B. The last four use Q4_K_M. For each
length 5, 16, 17, 33 and 65, supply token IDs
`5 + (193*i) % 1900` starting at zero-based position `i`.
All 30 CPU score vectors matched the parent bit for bit. These
are regression controls across architectures. Some models use
different projection paths.

### Matched CPU reference

Use the same Nano file and input IDs in llama.cpp build 10566
(`bb4caa754`). Set both thread counts to the worker limit, context
to 1024, batch and microbatch to 512 and GPU layers to zero.
Disable KQV and operation offload. Reuse a context cleared before
each timer. Measure `llama_decode` followed by an argmax over the
last row. GoAI creates fresh request state inside `Generate`.
The comparison therefore includes different state setup costs.
The eight-thread reference and twelve-worker GoAI runs came from
the sequence above. In a separate control run the twelve-thread
reference then eight-worker GoAI twice, with the four lengths below.

| Input | GoAI 8 ms | llama.cpp 8 ms | GoAI 12 ms | llama.cpp 12 ms |
| --- | --- | --- | --- | --- |
| 16 | 1005, 973 | 267, 267 | 838, 838 | 1234, 260 |
| 32 | 1008, 955 | 579, 586 | 928, 879 | 995, 850 |
| 128 | 2224, 2242 | 1245, 1248 | 2215, 2157 | 1616, 1575 |
| 512 | 8544, 8549 | 3995, 4013 | 8392, 8229 | 5310, 4400 |

All shared greedy winners agreed. The best observed llama.cpp
configuration still led at each length. At 512 tokens GoAI took
about 2.08 times as long even with its faster worker setting.

## Nano SIMD prefill

In the pure Go SIMD build on M2 Pro, the FP64 tile still accounted
for 36% of CPU samples across 16, 32, 128 and 512 input tokens.
The accelerated CPU dispatch covered Q4_K and Q6_K. Nano also
has Q5_0 projections. Eligible Q5_0 matrices now use FP32
accumulation in the macOS ARM64 SIMD build. The ordinary
`gguf.QMatMul` path retains its ordered FP64 arithmetic.
We tested a half-operand variant and kept full FP32 operands
for Q5_0 to avoid additional rounding.

ARM64 SIMD builds process eight independent Mamba-2 channels
together. The update rounds the decayed state before fusing
the input product and accumulates the readout in ascending
state order. Remaining channels use the scalar loop. Across
builds, the depthwise convolution work estimate now includes
the channel count. Previously a chunk of 128 rows and four
taps counted as 512 operations regardless of model width.

On Nano with cgo and SIMD, two 512-token trials took 3588
and 3655 ms with 128-row chunks and 3237 and 3320 ms with
256-row chunks. A separate pure Go SIMD trial at 512 rows
raised peak footprint from 649 MB at 256 rows to 782 MB for
a further 109 ms reduction. Dense CPU uses the 256-row limit.

### CPU comparison with SIMD enabled

Use Go 1.27.5 with `GOEXPERIMENT=simd`, cgo enabled and 12 logical
CPUs on M2 Pro. Run the same [CPU reference](#matched-cpu-reference)
with eight threads. Supply identical Nano 4B Q4_K_M input IDs
and time one greedy output per request. Warm with three input
tokens. Start six processes in sequence, parent `9a47dd51f`,
revision, llama.cpp twice, revision and parent. A first sweep
overlapped builds. Repeat the full sequence and sample once a
second for competing compilers, benchmark jobs and test processes.
None were detected during the repeat. Times below are milliseconds.

| Input | Parent | Revision | llama.cpp | Parent / revision |
| --- | --- | --- | --- | --- |
| 16 | 800, 817 | 793, 753 | 264, 265 | 1.05× |
| 17 | 491, 494 | 408, 410 | 278, 279 | 1.20× |
| 32 | 651, 651 | 519, 460 | 588, 593 | 1.33× |
| 128 | 1654, 1668 | 985, 972 | 1242, 1240 | 1.70× |
| 256 | 3148, 3154 | 1604, 1605 | 2122, 2157 | 1.96× |
| 512 | 6158, 6139 | 3057, 3047 | 3989, 4004 | 2.01× |

All greedy winners agreed. In separate four-, six-, ten- and
twelve-thread llama.cpp controls the 512-token times were 6261,
4746, 4560 and 5235 ms. GoAI led the tested CPU reference at
32 through 512 inputs. llama.cpp led at 16 and 17. With 16 inputs
only 15 rows enter prefill, below the FP32 tile threshold. The
GoAI process peak footprints were 654 and 649 MB on the parent,
642 and 646 MB on the revision.

The Nano checkpoint test compared full distributions against
serial generation at 16, 32, 64, 130 and 514 inputs. Maximum
softmax total variation was below 0.000141 on CPU and 0.008757
on CPUQ8K. All ten greedy winners matched.

```sh
GOEXPERIMENT=simd go test ./nlp -run '^TestNemotronHCPUCheckpoint$' -count=1 -v
GOEXPERIMENT=simd go test ./nlp ./format/gguf -run 'Mamba2ScanChannels|KQuantAMXF32Prefill'
```

Repeat the [six-model score comparison](#m2-panel-packing) with
SIMD and cgo enabled on both revisions. All 30 greedy winners
matched the parent. Of the 30 complete vectors, 24 matched bit
for bit. FP32 accumulation changed Gemma 3 and Nano scores at
17, 33 and 65 inputs. Maximum softmax total variation was below
0.003137 on Gemma 3 and 0.000241 on Nano. This check covers the
listed prompts and cannot establish identical longer generations.

## Nano short prompts

Previously the final prompt token made a separate pass through
every layer. At 16 tokens, that left 15 rows for prefill, below
the accelerated projection threshold. Keep the final prompt
row in the batch, update state for every row and slice the last
hidden state before normalization and vocabulary projection.
For large M2 projections, use partial tiles from two rows and
transpose 32 padded FP32 weight rows together.

A four-row threshold alone regressed two-token latency from
299 and 322 ms to 526 and 512 ms on Nano 4B Q4_K_M. Without
SIMD, batching two rows took 516 and 401 ms versus 301 and
357 ms with separate decode. Keep the separate decode for two
and three rows outside the M2 SIMD path.

The transpose trades scratch for contiguous writes. At 16384
features each worker can use just over 2 MiB of temporary FP32
rows instead of 256 KiB. Check the strided transpose against
individual float bits and partial half tiles against a scalar
reference with rounded operands.

Repeat the [six-model comparison](#m2-panel-packing) at lengths
2, 3, 5, 8, 15, 16, 17, 33 and 65. All 54 greedy winners matched
the parent. Of the 54 score vectors, 35 were bit-identical.
The other 19 were on LFM2, Gemma 3 and Nano. The largest softmax
total variation was below 0.004311 on Gemma 3. Nano matched all
11 serial CPU winners through 514 inputs, with maximum softmax
total variation below 0.000328. These checks cover one greedy
output per prompt. Dense and routed synthetic fixtures also
check the next two decoding steps.

### Short CPU comparison

Compare Nano 4B Q4_K_M against `0d016ae44` on M2 Pro using
Go 1.27.5, cgo, `GOEXPERIMENT=simd` and 12 logical CPUs. Use
the same [llama.cpp CPU setup](#matched-cpu-reference) with
eight threads and identical input IDs. Warm each process with
three tokens. Request one greedy output for each length below.
Run parent, revision, llama.cpp twice, revision and parent.

The first two sequences overlapped builds. In the final sequence,
sample competing test, compiler, linker and benchmark processes
every half second. Repeat a whole process if their combined
CPU usage exceeds 65% of one logical CPU. Report both retained
times in milliseconds and the ratio of the two GoAI means.

| Input | Parent | Revision | llama.cpp | Speedup |
| --- | --- | --- | --- | --- |
| 2 | 281, 280 | 182, 197 | 52, 64 | 1.48× |
| 3 | 534, 594 | 216, 238 | 67, 77 | 2.48× |
| 4 | 714, 696 | 200, 219 | 82, 91 | 3.37× |
| 8 | 677, 682 | 209, 234 | 137, 160 | 3.07× |
| 12 | 648, 643 | 221, 246 | 204, 231 | 2.76× |
| 15 | 754, 782 | 232, 261 | 260, 302 | 3.12× |
| 16 | 792, 803 | 243, 278 | 258, 284 | 3.06× |
| 17 | 426, 407 | 247, 283 | 283, 288 | 1.57× |
| 24 | 452, 443 | 279, 313 | 380, 386 | 1.51× |
| 32 | 486, 461 | 287, 318 | 604, 591 | 1.57× |
| 64 | 650, 612 | 471, 500 | 827, 882 | 1.30× |
| 128 | 1001, 972 | 784, 793 | 1413, 1565 | 1.25× |

The three implementations agreed on the top token for every
length. llama.cpp had the lower mean at 2 through 12 tokens,
GoAI at the tested lengths from 15 through 128. At 16 tokens
the difference was just 4% across two runs. Treat the crossover
as approximate.

Lightning 30B-A3B Q4_0 also matched all 11 serial CPU winners.
Its maximum softmax total variation was below 0.000000578. A
separate 12-thread llama.cpp run on Nano measured 260 ms at 16
inputs and 266 ms at 17, close to the GoAI means. This control
had a slow warmup and was outside the monitored sequence.

## Direct Q5 projections

A profile of Nano 4B Q4_K_M at two, three, four and eight inputs
showed separate costs for unpacking Q5_0, transposing the decoded
weights and multiplying a 32-row tile. For two to four rows the
M2 SIMD path now unpacks each 32-weight block once and uses the
values directly for all input rows. The two-row loop issues half
the activation loads of the four-row loop. For three rows, the
last lane repeats a valid input and its result is discarded.

The first prototype also used this loop twice at eight inputs.
Nano took 247 and 244 ms versus 226 ms for the packed control.
Keep the packed path above four rows and preserve segmented
accumulation beyond 8192 features. Only the FP32-enabled path
uses this reduction. The ordinary ordered FP64 projection stays
unchanged.

Check the eight FP32 partial sums and their pairwise reduction
against a scalar implementation with independent weight unpacking.
Check the result against the ordered FP64 dot as well. Include
nonfinite inputs, for which the accelerated path declines the
result, and five rows as a dispatch control.

```sh
GOEXPERIMENT=simd go test ./format/gguf -run 'Q50|KQuantAMXF32Prefill' \
  -bench BenchmarkQ50ShortF32 -benchtime=300ms -count=5
```

Use Go 1.27.5 with cgo and SIMD on the M2 Pro. Run the same
benchmark file on `494cc8a84` and the revision. For 1024 outputs
and 3136 features, median projection time in microseconds across
five runs changed as follows.

| Input rows | Parent | Revision | Speedup |
| --- | --- | --- | --- |
| 2 | 259.0 | 131.0 | 1.98× |
| 3 | 257.8 | 176.0 | 1.46× |
| 4 | 254.8 | 165.7 | 1.54× |
| 5 | 254.9 | 255.3 | 1.00× |
| 8 | 261.1 | 260.6 | 1.00× |

The first three shapes used 30 allocations per call versus 29.
For two rows, median allocated bytes fell from 14112 to 9280.
The projection benchmark includes the returned tensor.

Repeat the [short CPU comparison](#short-cpu-comparison) twice,
with 2, 3, 4, 5 and 8 input tokens. Use 12 logical CPUs for GoAI
and eight threads for llama.cpp. Each cell below gives median
milliseconds to one greedy output over four processes.

| Input | Parent | Revision | llama.cpp | Parent / revision |
| --- | --- | --- | --- | --- |
| 2 | 192.5 | 138 | 53.5 | 1.39× |
| 3 | 223 | 199 | 72 | 1.12× |
| 4 | 207 | 160.5 | 82 | 1.29× |
| 5 | 214 | 205 | 100 | 1.04× |
| 8 | 223 | 220 | 142.5 | 1.01× |

All greedy winners agreed. llama.cpp still led at each length.
The last two rows follow the same kernel on both GoAI revisions
and help estimate timing noise. In the first sequence the
three-token ratio was only 1.04× and in the second it was 1.23×.
Nano agreed with serial CPU decoding at all 11 checkpoint lengths
through 514 tokens. Maximum softmax total variation was below
0.000328.

For the [six-model score comparison](#m2-panel-packing), use
lengths 2, 3, 4, 5, 8, 15, 16, 17, 33 and 65 with SIMD and cgo
enabled. All 60 top tokens matched the parent. Of the 60 score
vectors, 54 matched bitwise. Gemma 3 scores changed at 3, 4 and 5
inputs and Nano scores at 2, 3 and 4. Maximum softmax total
variation was below 0.001438. These are one-step checks.

## Quantized projection scheduling

The fixed split assigned the same number of output rows to
workers even if some finished earlier. Compare that split with
a shared counter, targeting one, two, four, eight, sixteen and
thirty-two ranges per worker. In a Nano screen, generating eight
tokens after one input took 1094 ms with one range per worker,
950 ms with four and 1009 ms with eight. Sixteen and thirty-two
took 981 and 958 ms. The two fixed-split controls took 1229
and 1181 ms. These are exploratory timings with fresh goroutines.

The first pool trial targeted four ranges per worker using the existing
bounded pool. The caller participates. Workers claim disjoint
ranges and preserve the original alignment and dot order.
The new path requires at least four workers, at least 2²⁰
units of estimated work and at least two aligned groups per
worker. Smaller jobs keep the previous scheduling policy.

### Nano scheduling before the contention guard

Compare `9a2b0e886` with the revision on M2 Pro, Go 1.27.5,
cgo and SIMD enabled. Repeat the [monitored CPU comparison](#short-cpu-comparison)
twice. Use 12 logical CPUs for GoAI and eight threads for llama.cpp.
The table reports median milliseconds across four processes per
implementation. The final row times a separate GoAI generation
call after the one-output requests in each process.

| Inputs | Outputs | Parent | Pool trial | llama.cpp |
| --- | --- | --- | --- | --- |
| 2 | 1 | 125.5 | 110.5 | 50 |
| 3 | 1 | 178 | 169 | 69.5 |
| 4 | 1 | 155 | 142 | 81 |
| 8 | 1 | 207 | 180 | 137 |
| 12 | 1 | 221.5 | 194.5 | 206 |
| 16 | 1 | 231.5 | 214.5 | 262.5 |
| 32 | 1 | 282 | 268.5 | 584 |
| 128 | 1 | 776 | 715.5 | 1272.5 |
| 1 | 8 | 1164 | 977 | — |

All sampled IDs matched where compared. More CPU time went
into the faster runs. Median user CPU time across a whole GoAI
process including warmup increased from 21.66 to 22.93 seconds.
These measurements do not establish energy savings or higher
throughput with competing requests.

### Concurrent experts

For a separate control, use the synthetic token IDs from the
[six-model comparison](#m2-panel-packing). Warm with three tokens.
Run parent, pool trial, pool trial and parent in separate processes.
Time eight outputs after a single token, then one output for 4,
16 and 32 tokens. For Qwen3.5 2B Q4_K_M the 32-token mean fell
from 1054 to 944.5 ms. LFM2.5 1.2B fell from 83.5 to 73.5 ms.
Gemma 3 1B fell from 162 to 158.5 ms and its four-token control
rose from 84 to 84.5 ms.

On Lightning 30B-A3B the 32-token mean increased from 1191.5
to 1292 ms. Several experts can submit projections concurrently.
A nonblocking reservation lets only one projection use the shared
queue at a time. Others immediately use their original static
split. Repeat the same control with the reservation in place.
The numbers below are mean milliseconds from two processes per
build. All sampled IDs matched.

| Inputs | Outputs | Parent | With reservation |
| --- | --- | --- | --- |
| 1 | 8 | 1030.5 | 937.5 |
| 4 | 1 | 369.5 | 330 |
| 16 | 1 | 799 | 724.5 |
| 32 | 1 | 1184 | 1080.5 |

### Final scheduling comparison

Repeat the Nano protocol with the reservation enabled. The table
gives medians from four processes per implementation. The
first parent process took 13.40 seconds including loading and
warmup. Only the individual warmed requests enter the table.

| Inputs | Outputs | Parent ms | Revised ms | llama.cpp ms |
| --- | --- | --- | --- | --- |
| 2 | 1 | 132 | 114.5 | 51 |
| 3 | 1 | 189 | 172.5 | 71.5 |
| 4 | 1 | 164 | 152 | 82.5 |
| 8 | 1 | 218 | 184 | 150.5 |
| 12 | 1 | 229.5 | 198 | 215.5 |
| 16 | 1 | 244 | 213 | 291 |
| 32 | 1 | 291.5 | 265.5 | 667.5 |
| 128 | 1 | 793.5 | 746.5 | 1406.5 |
| 1 | 8 | 1197.5 | 1038 | — |

The reference retained the lead at two through eight inputs.
At 12 inputs the difference was small and timings overlapped.
Median process user CPU time rose from 21.41 to 22.81 seconds.
All 60 CPU score vectors in the [direct Q5 check](#direct-q5-projections)
matched the parent bit for bit. Exercise concurrent and nested
worker use separately.

```sh
GOEXPERIMENT=simd go test -race ./format/gguf \
  -run 'TestQuant(Aligned|Nested)Ranges' -cpu=1,2,4,8,12 -count=5
```

## Single-row Q5 decode

On Nano 4B Q4_K_M a 32-output CPU profile attributed 18.2% of
samples to the ordered eight-column dot and 15.4% to Q5_0
expansion. In the M2 SIMD build the FP32-enabled CPU backend now
consumes eligible single-row Q5_0 blocks in registers. Two vector
accumulators process the low nibbles and two process the high
nibbles. Combine them after the last block. The ordinary
`gguf.QMatMul` still uses the ordered FP64 reduction. Nonfinite
FP32 results fall back to the existing calculation.

In a preliminary 16-output sweep, two vector accumulators across
both halves took 1787, 1768, 1687 and 1641 ms. Four took 1650,
1748, 1499 and 1519 ms. Use the same [monitored CPU protocol](#short-cpu-comparison)
with parent `9a2b0e886`, Go 1.27.5, cgo, SIMD and 12 logical CPUs
on M2 Pro. Run the six-process sequence twice and use eight
threads for llama.cpp. Each timed request includes prefill and
all greedy outputs. Clear state between requests and continue
until the fixed output count even if an end token appears.

| Inputs | Outputs | Parent ms | Revised ms | llama.cpp ms |
| --- | --- | --- | --- | --- |
| 1 | 32 | 3886 | 2892 | 906 |
| 16 | 16 | 1997.5 | 1555 | 684.5 |
| 32 | 16 | 2036 | 1628 | 1026 |

Medians cover four processes per implementation. The revision
and parent produced identical token IDs. llama.cpp led on time
for every request. It agreed on both 16-output requests and on
the first 28 of 32 outputs from one input. The final four tokens
in that timing therefore used different predictions.

Use the same six checkpoints as the [direct Q5 test](#direct-q5-projections)
and include a single-token input. All 66 greedy winners matched
the parent. Twelve score vectors changed, eleven on Gemma 3 and
one on Nano. For a second check, start each model with token 5,
record the entire score vector, then feed `5 + (193*i) % 1900`
for positions 1 through 31 regardless of the predicted ID.
All 192 winners agreed and 128 vectors matched bit for bit.
Maximum softmax total variation across both checks was below
0.0000121. These samples cannot establish identical generation
for arbitrary prompts.

## CPUQ8K hybrid decode

Single-token Mamba-2 used to update the entire state matrix,
then read it again one column at a time. Both decode and prefill
now accumulate each row's contribution as they update it.
Workers own disjoint heads and visit state indices in ascending
order. ARM64 SIMD builds process eight channels at a time, with
a scalar tail. The scalar implementation uses the same loop
order on other builds.

### Why the replay matters

Nano 4B Q4_K_M uses several weight formats. The CPUQ8K backend
accelerated its Q4_K and Q6_K layers but sent single-row Q5_0
projections through the ordered FP64 fallback. In a 32-output
profile the ordered dot and Q5_0 expansion together accounted
for 25% of CPU samples. We screened two alternative reductions.

An integer-dot prototype changed the greedy continuation at
token 29. Routing Q5_0 to the FP32-enabled CPU kernel preserved
all three free-running continuations. Combined with the recurrent
change it reduced median generation time from 3544 to 1677.5 ms
for 32 outputs from one input. But under fixed histories this
combination changed seven Gemma 3 winners and one Nano winner
across 192 predictions. We rejected both projection changes.
The shipped CPUQ8K projection order remains unchanged.

Use the [single-row decode checks](#single-row-q5-decode) on
six architectures, explicitly selecting CPUQ8K with cgo and SIMD.
With the recurrent change alone, all 66 single-step score vectors
and all 192 replay vectors matched the parent byte for byte.
Compare the head update independently with the earlier two-pass
formula over five consecutive updates, including widths smaller
than, equal to and larger than a SIMD group.

```sh
GOEXPERIMENT=simd go test ./nlp -run 'Mamba2HeadMatchesTwoPass|Mamba2DecodeMatchesForward'
```

### Recurrent update measurements

Compare `8b69929af` with the recurrent change alone on Nano 4B
Q4_K_M. Follow the [single-row decode protocol](#single-row-q5-decode)
once per backend with Go 1.27.5, cgo, SIMD and 12 logical CPUs
on M2 Pro. Run parent, revision, llama.cpp twice, revision and
parent. Warm each process with three tokens. Repeat processes
with detected competing builds as in the short CPU comparison.
Use eight CPU threads in llama.cpp build 10566. Each cell gives
the mean milliseconds for two processes, including prompt
processing and all greedy outputs.

| Backend | Input | Output | Parent | Revised | llama.cpp | Speedup over parent |
| --- | --- | --- | --- | --- | --- | --- |
| CPU | 1 | 32 | 2864.5 | 1986 | 913 | 1.44× |
| CPU | 16 | 16 | 1548 | 1137 | 686.5 | 1.36× |
| CPU | 32 | 16 | 1597 | 1180.5 | 1016.5 | 1.35× |
| CPUQ8K | 1 | 32 | 3524.5 | 2638 | 967 | 1.34× |
| CPUQ8K | 16 | 16 | 1997.5 | 1558 | 739 | 1.28× |
| CPUQ8K | 32 | 16 | 2129 | 1668 | 1136.5 | 1.28× |

Both GoAI backends reproduced their parent continuations.
llama.cpp led all timings. Its 16-output sequences matched,
while its final four tokens differed in the 32-output case.

For one synthetic head of width 64 and 128 states, compare
the two-pass and fused updates with a single caller. Median
time across five 200 ms runs fell from 34.75 to 4.02 µs with
the default toolchain settings and from 36.09 to 1.85 µs with
SIMD. This isolates the recurrence and excludes convolution,
normalization, projections and head scheduling.

```sh
GOEXPERIMENT=simd go test ./nlp -run '^TestMamba2HeadMatchesTwoPass$' \
  -bench '^BenchmarkMamba2HeadUpdate$' -benchtime=200ms -count=5
```
