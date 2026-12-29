# Checking inference against an independent runtime

A comparison has three independently testable parts. The tokenizer must turn
the same text into the same IDs. The decoder must produce the expected next-token
distribution given those IDs. The serving layer must apply the requested
context, sampling and cache settings. Testing text completion alone makes it
hard to tell which part diverged.

## An architecture-diverse M2 Pro campaign

We ran 11 trained causal GGUF checkpoints against llama.cpp b13171 on an M2 Pro
with 32 GB of memory. The goai runtime revision was `f265d06a4`. Three raw prompts
exercised prose, indented code, and multilingual text. The 376 input positions
were teacher-forced: each engine received the same next input even when its
preferred token differed. Each vocabulary row was checked for finite values,
cosine similarity of at least 0.995, and softmax total variation (TV) of at
most 0.10. TV measures how much probability mass moves between the two
distributions. Exact top-token agreement was recorded separately.

The table reports the **worst row TV** against the offloaded llama.cpp
reference. CPU runs with cgo disabled exercised the portable Go path.
Metal ran on the nine architectures supported by that public GGUF decoder.
The reference used a 256-token effective context, float32 K/V and disabled
Flash Attention. The checkpoint hashes, exact token arrays and per-backend
outcomes include both passing and failing comparisons.
[Checkpoints and inputs](../internal/benchcompare/ggufparity/testdata/m2-20261217/checkpoints.json) ·
[Machine-readable results](../internal/benchcompare/ggufparity/testdata/m2-20261217/results.json)

| Checkpoint | Architecture or feature exercised | Input positions | Portable CPU | Metal |
| --- | --- | ---: | ---: | ---: |
| Pythia 70M | GPT-NeoX | 36 | 0.00112 | CPU only |
| Mamba 370M | Recurrent state-space model | 36 | 0.00001 | CPU only |
| Qwen3.5 0.8B | Gated DeltaNet and full attention | 32 | 0.03263 | 0.03278 |
| Gemma 3 1B | Local and global attention | 35 | 0.05125 | 0.05107 |
| TinyLlama 1.1B | Llama grouped-query attention | 41 | 0.04858 | 0.04862 |
| LFM2.5 1.2B | Short convolution and attention | 34 | 0.04831 | 0.04924 |
| LFM3 1.7B | Gated attention and sliding windows | 31 | 0.05579 | 0.05667 |
| Granite 4.2 3B | Granite residual and embedding scales | 35 | 0.09501 | 0.09499 |
| Phi-4 Mini | Phi-3 split projections and context-dependent LongRoPE | 30 | 0.02982 | 0.03027 |
| Qwen3 4B | Dense Qwen3 with normalized queries and keys | 32 | 0.00703 | 0.00718 |
| Sharp Spark X2.5 4B | Partial rotary embeddings and sliding attention | 34 | 0.02317 | 0.01949 |

All 11 portable CPU checkpoints and all nine Metal checkpoints passed against
this reference. The Metal comparison included 635 rows across incremental,
batched and final-row paths, with 624 matching top choices. Repeated API modes
can score the same position. The cgo-enabled CPU build passed on ten of 11
checkpoints. Its Qwen3.5 `Generate` selected CPUQ8K and reached TV 0.14768.
These short prompts screen for implementation drift. Long-context, chat,
tool-calling and sampling behavior need their own workloads.

### Replay after the long-prefix MLA change

On the M2 Pro we replayed the same 11 checkpoints, archived b13171 reference
rows and three prompts at the head of [#2347](https://github.com/jxsl13/goai/pull/2347).
The nine Metal checkpoints passed on all 635 API rows, with 624 matching top
tokens, minimum cosine 0.99846 and maximum TV 0.09499. The portable CPU
build passed all 150 rows for Pythia and Mamba, with 150 matching top tokens
and maximum TV 0.00113 or less. All 33 HTTP prompt token arrays matched their
reference. These short-context cases exercise shared decoder and serving
behavior. DeepSeek's long-prefix dispatch has a separate
[trained-model comparison](perf-notes-mla.md#complete-decoder-measurements).

## Controls that changed the interpretation

- **Reference arithmetic.** With llama.cpp's quantized CPU kernels as the
  reference, every checkpoint crossed the threshold on at least one row.
  Even llama.cpp CPU versus llama.cpp Metal on the same weights reached TV
  0.220 on TinyLlama and 0.159 on Qwen3.5. As an independent arithmetic
  control, we expanded those same GGUFs to float32 with llama.cpp and
  regenerated the reference on CPU. Goai's portable CPU and Metal passed
  all 73 teacher-forced positions. The portable CPU maximum TV was below
  0.000005 across the pair. Qwen3.5's native CPUQ8K route still reached
  0.146, while `QuantQwen35.DecodeStep` with an explicit ordinary CPU
  context passed. Keep the CPUQ8K discrepancy visible when reporting
  probability-sensitive applications. A separate single-projection control on
  768 real Q4_K and Q6_K outputs agreed with independent GGML Q8_K vector
  dots within 3.6e-7. Using float activations with the same decoded weights
  changed a projection by up to 0.014. This verifies the sampled kernels'
  arithmetic. A second full-graph control kept independently decoded weights
  and float32 dot products fixed across 4,256 projections. Rounding just the
  activations to Q8_K and back raised maximum TV from 0.00000284 to 0.147
  at the same outlying position. Activation rounding alone can reproduce the
  failure. Expanding quantized weights preserves
  the checkpoint being tested rather than recovering its original trained
  precision. [Reference-to-reference controls](../internal/benchcompare/ggufparity/testdata/m2-20261217/reference-controls.json)
- **Batch shape at a ring wrap.** We compared 517 Gemma 3 positions spanning
  the 512-token sliding window. Incremental goai Metal versus a batched Metal
  reference reached TV 0.279, first crossing the limit at position six.
  Setting the reference microbatch to one yielded 517/517 matching top tokens
  and maximum TV 0.00572. A batched last-row call also passed at position 516.
  Matching the dispatch shape isolated a numerical difference that occurred
  well before the first wrap. [Long prompt IDs](../internal/benchcompare/ggufparity/testdata/m2-20261217/gemma3-window-input.json) ·
  [PyTorch on batched numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
- **Context and serving.** With Phi-4 Mini, a test that let goai use the
  131,072-token training context compared long-context rotary factors with
  the reference's short-context factors. Matching the effective context at
  256 moved the CPU comparison from TV 0.352 to 0.02982 and from 30/33 to
  33/33 matching top choices in the original step and last-row traces.
  Check the per-slot context on the HTTP route as well as in a numerical
  test harness. [Phi CPU serving regression](https://github.com/jxsl13/goai/pull/2302)
- **Tokenization.** Test the raw text surface separately with whitespace,
  newlines, Unicode and literal strings resembling control tokens. This
  campaign exposed a missing default beginning-of-sequence token in
  TinyLlama serving and different indentation tokens on Gemma 3. Capture
  the actual IDs delivered to the inference engine when testing the fix.
  The GPT-NeoX and Mamba BPE vocabularies also encode a four-space indent
  as a single added token. Check both its ID and its decoded bytes. The
  actual completions route matched 27/33 reference token arrays before these
  fixes and 33/33 after them. [Byte-BPE regression](https://github.com/jxsl13/goai/pull/2305)
  [SentencePiece regression](https://github.com/jxsl13/goai/pull/2301)
- **Load failures.** A separate Mamba 130M Q8_0 file failed GGUF validation
  in llama.cpp because a 48-element row did not fit a 32-element quantization
  block. Its float16 sibling loaded in the peer but goai's quantized Mamba
  loader rejected the projection type. The Mamba 370M Q8_0 file above
  exercised a valid, supported recurrent checkpoint.

## Beyond next-token logits

BGE-small-en-v1.5 F16 exercised the BERT encoder through `/v1/embeddings`.
The same three text inputs used CLS pooling and L2 normalization on both
servers. All six 384-component vectors from goai CPU and Metal agreed with
llama.cpp CPU to cosine above 0.999999 and maximum component error below
0.00032. Each single-input vector equaled its row from the batched request.
For model components that expose images or embeddings, compare the actual
output tensors at that boundary.

Additional portable CPU checks covered Hy-MT2 1.8B translation and
SmolLM2 1.7B. Against llama.cpp CPU on 24 matched prefixes per model, raw
top-one agreement was 23/24 and 22/24 respectively. CPUQ8K gave 23/24 and
24/24. Hy-MT2's first French translation token remained a disagreement.
These are top-choice checks and do not have the full-distribution coverage
of the matrix above. The trained PaddleOCR projector also passed a separate
float32 Transformers tensor comparison. For broader operator, gradient,
checkpoint and platform coverage, see the [library correctness guide](library-correctness.md).

## Reproduce a comparison

Build the [reference worker and verifier](../internal/benchcompare/ggufparity/README.md).
For example, to reproduce the TinyLlama row, set `model` to the GGUF and
`libdir` to llama.cpp's release library directory. Run from the repository root.

```sh
fixtures=internal/benchcompare/ggufparity/testdata/m2-20261217
jq '.checkpoints[] | select(.id == "tinyllama") | .inputs' "$fixtures/checkpoints.json" > /tmp/tinyllama-ids.json
/tmp/goai-llama-reference "$libdir" "$model" /tmp/tinyllama-ids.json /tmp/tinyllama-ref off gpu 1
go run ./internal/benchcompare/ggufparity -model "$model" -backend metal \
  -inputs /tmp/tinyllama-ids.json -reference /tmp/tinyllama-ref -report /tmp/tinyllama-report.json
```

To replay the tokenizer check through the HTTP handler, supply a JSON file
mapping the chosen checkpoint IDs to their local filenames and run
`GOAI_TEST_GGUF_PROMPT_MODELS=/path/to/paths.json go test ./cmd/gollama -run '^TestGGUFPromptIDsAgainstLlamaCPP$' -count=1 -v`.
The engine captures the IDs before any model arithmetic.

For the quantized CPU reference, replace `gpu` with the CPU thread count (six
in this campaign). For the portable goai control, use `CGO_ENABLED=0` and
`-backend cpu`. For the expanded-weight control, generate the reference with
`llama-quantize --allow-requantize --pure "$model" /tmp/model-f32.gguf F32`,
then give goai the original GGUF. For the Gemma wrap control, pass the
committed long-prompt array to the worker with `off gpu 1 1` to limit the
physical microbatch to one token. Compare with `-mode step`.

A useful failure report contains the first divergent row, its input prefix,
the reference top-two margin, both backend placements, the effective context,
the physical batch shape and the exact GGUF hash. This lets another developer
reproduce the difference before changing a tolerance. For distribution-level
comparison methods, see the
[llama.cpp perplexity and KL-divergence guide](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/perplexity/README.md).

## Diagnose a disagreement between servers

Capture the exact emitted token IDs, including special tokens. Locate
the first difference before comparing logits. Decode the two IDs for
readability only. Re-encoding a text stream can change segmentation.
Confirm that observing the logits still produces the original output.
Use separate runs for timing.

Replay the common prefix through the serving scheduler and through
a second implementation with higher precision. Vary precision and
prefill chunk boundaries independently. Preserve the final prompt
token split and record the actual chunks, including any imposed by
a memory guard. Report greedy winners separately from cosine and
probability differences. A missing winner match after the histories
have diverged says little about the original disagreement.

On M2 Pro, set `GOAI_TEST_MLX_QWEN36_35B` to the local
Qwen3.6-35B-A3B-4bit folder and run
`go test ./cmd/gollama -run '^TestMLXQwen36ReportParity$' -count=1 -v`.
The test verifies both prompt hashes, greedy generation and the
winner at every forced step. See the [Qwen3.6 server audit](perf-notes-omlx.md#first-differing-qwen36-server-tokens)
for the reference procedure and distribution-level exceptions.

### Replay full MLX vocabulary rows

Set `GOAI_TEST_MLX_REPORT_DIR` to an existing empty directory to
export the forced histories and little-endian FP32 logits from the
trained report tests. Allow about 122 MiB for the two 35B cases.
The test refuses to overwrite an existing report directory. Export
and replay one checkpoint at a time, in separate processes, to free
model memory between runs. Use the same local checkpoint for both.

With `MODEL35` pointing at Qwen3.6-35B-A3B-4bit, run the following
on an M2 Pro. The Python environment needs NumPy, MLX and mlx-lm.
The published comparison used MLX 0.32.5 and mlx-lm 0d4d3d04f8ab
from oMLX 0.8.7.

```sh
out=$(mktemp -d)
GOAI_TEST_MLX_REPORT_DIR="$out" GOAI_TEST_MLX_QWEN36_35B="$MODEL35"   go test ./cmd/gollama -run '^TestMLXQwen36ReportParity$' -count=1 -v
python3 internal/benchcompare/mlx_report.py "$MODEL35"   "$out/report-198" "$out/report-2492" > "$out/full.json"
python3 internal/benchcompare/mlx_report.py "$MODEL35"   "$out/report-198" "$out/report-2492" --half-kv --chunk 512 > "$out/split.json"
```

The Python command returns 1 for any winner mismatch, a GoAI winner
different from the supplied history, cosine below 0.995 or total
variation above 0.10. Inspect both JSON results even when the first
run fails. The original FP32 comparison flags outputs 12 and 49 in
the short and long cases respectively. The split control flags only
49. Keep both results. See the [router sensitivity measurements](perf-notes-omlx.md#qwen36-router-sensitivity-on-m2-pro)
for the isolated expert substitutions and their limits.

### Score the first differing greedy token

Use this diagnostic when two builds produce different continuations
on identical token inputs. Request `return_tokens: true` from the
native `/completion` endpoint with temperature zero. Use the same
local model, prompt IDs and output length on both builds. Disable
penalties, constraints and token biases that could change the winner.
Pair responses by input and trial, never by completion order.

Write one JSON object per line to `pairs.jsonl`. Each field is a
nonempty array of token IDs. The two output arrays must have equal
length. This example first differs at output position two.

```json
{"prompt":[1000,32],"baseline":[11,42],"candidate":[11,43]}
```

```sh
python3 internal/benchcompare/mlx_report.py "$MODEL" --paired pairs.jsonl > decisions.json
python3 internal/benchcompare/mlx_report.py "$MODEL" --paired pairs.jsonl --half-kv > rounded.json
```

The model directory must declare `vocab_size` in its configuration
or nested `text_config`. Each differing pair gets a fresh MLX-LM
cache. Prefill in one pass, then feed the shared output tokens one
at a time. Stop before the first difference so both choices are
evaluated on the same history. Record and position numbers start
at one. The margin is the reference winner's logit minus the
runner-up's. Each choice reports its token ID, rank and logit gap
from the winner. Equal logits share a rank.

A successful paired command means the diagnostic ran. Identical
pairs skip model evaluation and can still be wrong. Use the full
vocabulary replay above for distribution checks. A small margin
does not excuse a changed output. See the [9B investigation](perf-notes-omlx.md#first-decision-audit-for-dense-mlx4).

## Qwen3 CPU and Metal reference selection

Use Qwen3-4B-Instruct-2507 Q4_K_M from the matrix above on a 19-core
M2 Pro, Go 1.27.5 and llama.cpp b13435 (`0c93da0d7`). Run the
[parity worker](../internal/benchcompare/ggufparity/README.md) with
flash attention off, float32 K/V, four CPU workers or full Metal
offload. Both references used context 256. The short probe uses
`[[12,43,72],[51,30,18,19],[12,43,72]]` and microbatch 4. The
corpus uses the three `qwen3` inputs in
[checkpoints.json](../internal/benchcompare/ggufparity/testdata/m2-20261217/checkpoints.json)
and microbatch 12. Report maximum total variation over all three
API modes, including the final-row checks.

| GoAI backend | llama.cpp reference | Short probe | 32-token corpus |
| --- | --- | ---: | ---: |
| cpu | CPU | 0.30454 | 0.26741 |
| cpu-q8k | CPU | 0.03117 | 0.07669 |
| metal | CPU | 0.30469 | 0.26742 |
| cpu | Metal | 0.00331 | 0.00703 |
| cpu-q8k | Metal | 0.30379 | 0.26742 |
| metal | Metal | 0.00333 | 0.00718 |

The two llama.cpp references themselves differed by TV 0.22327 and
0.30353 at the first positions of the two distinct short inputs.
With either CPU weight repacking disabled or microbatch one, the
CPU reference still picked token 1124 at both positions. The native
`gollama` CPU engine selected 1124 for both single-token requests.
A CGO-disabled build picked 61804 for input 12 and 2210 for input
51, matching the Metal reference. This comparison shows sensitivity
to the projection backend. It does not establish which result is
closer to the unquantized model.

On the 32-token corpus, CPUQ8K passed the default distribution checks
against llama.cpp CPU. In case 2 at zero-based position 7, step and
forward selected 595 while the CPU reference selected 2311 with a
0.154 logit margin. The same row passed the TV limit at 0.05008.
Use `-require-top` when a change of winner must fail the check.

## Checking the Qwen3.6 Metal reference (#2320)

Two runtimes using the same GGUF can still disagree because of how they
observe intermediate results, issue the last prompt token, or decode packed
weights. We tested these separately for Qwen3.6-35B-A3B UD-Q4_K_M on
M2 Pro, using GoAI `7307eb462` and llama.cpp b13435. The inputs were the
[report prefixes and essay prompt](perf-notes-grouped-experts.md#qwen36-prompt-chunk-size-and-logit-drift-1928-2320).
The comparisons cover all 248,320 logits at the last prompt position and
four teacher-forced continuation positions.

### Check that tracing preserves the result

Compare the complete output bytes from a traced call with a fresh
uninstrumented call on the same IDs. A callback that requested many
intermediate tensors changed a 512-token continuation on its own
(TV 0.99903). An intermediate routing tap changed the eighth expert at
block 2, position 96 from 186 to 85. Reading the selected IDs after the
last operation of the fused routing group retained expert 186. Capturing
the layer inputs with the public getter also preserved the complete
output bytes. Replaying only that expert replacement reduced relative
L2 error against the undisturbed next-layer input from 0.01520 to
0.000114. Use a verified tap for each tensor used in a diagnosis.

### Match how the terminal token enters the graph

For the 2,048-token report, run four combinations of two choices on
the peer. Process the terminal token in the last prompt batch or in a
separate one-row call. In each case, request or suppress intermediate
output logits. Within a fixed segmentation, requesting logits left all
five output vectors byte-identical across both repetitions. Processing
the final token separately changed its winner from 2236 to 460, changed
two of five winners overall, and produced maximum TV 0.92204. Changing
the physical chunk width from 256 to 512 while keeping the terminal token
in the batch gave identical output in the earlier control. Even with
the terminal call matched, the two runtimes still differed substantially.

### Check both runtimes against the stored weights

At block 0, token 0, a GoAI diagnostic matched both the half-input,
half-weight Q8 product and the peer's float32 output for the main QKV
projection. The normalized input to the routed experts and all eight
selected expert IDs then agreed. The weighted expert output still
differed. Compare each quantized format independently at this boundary.

The 16,777,216 selected Q4_K gate/up weights decoded identically with
the GGUF calculation and b13435's CPU decoder. The peer's Metal
prefill kernel divides the high-nibble block scale by `16.h`, rounding
the quotient to binary16 before float32 arithmetic. Across the selected
matrices this changed 40,630 of 65,536 scales. For example, with block
scale 0.000040531158447265625, nibble 15 and group scale 63, the
scaled nibble contributes 0.01673269 versus 0.01718330 with the CPU
calculation before applying the group offset. [Metal dequantization](https://github.com/ggml-org/llama.cpp/blob/b13435/ggml/src/ggml-metal/kernels/dequantize.h#L514)
· [CPU dequantization](https://github.com/ggml-org/llama.cpp/blob/b13435/ggml/src/ggml-quants.c#L1539)

Using the Metal scale rounding in an offline calculation reproduced the
peer's prefill expert update to 0.00000034 relative L2. Using the usual
GGUF weights with the same half operands gave 0.00325. GoAI's expert
update agreed with its float64 GGUF calculation to 0.00000092. These
measurements cover the selected weights and one routed update.

Finally, change only that divisor to `16.f` in a temporary peer build.
Its first prediction on the 2,048-token report changed from 2236 to 22371.
The GoAI diagnostic matching Q8 and narrow-projection arithmetic also
chose 22371. Across five full vocabulary rows it matched four top tokens,
with minimum cosine 0.96934 and maximum TV 0.73019. At 512 tokens the
maximum TV was 0.50500. The reference change explains a specific arithmetic
difference, while the full-model distributions still exceed the project
limits.


### Stream the complete model at higher precision

The [optional FP32 runner and fixture](../internal/benchcompare/ggufparity/README.md#stream-a-qwen35-fp32-reference)
evaluate the same GGUF with unmodified eager Transformers decoder blocks.
A separate implementation evaluated the recurrent updates, attention,
routing and matrix products in float64. Both stream actual packed
weights by layer. At 512 report tokens and four teacher-forced tokens,
the 35B FP32 forward pass took 27.7 s on one CPU thread with peak
process RSS of 1.43 GiB. First qualify the adapter on the dense 2B
model. Across ten full-vocabulary rows at 64 and 512 tokens it matched
every b13435 top token, with minimum cosine 0.999531 and maximum TV
0.006147.

| 35B fixture | Matching FP32/FP64 top tokens | Lowest cosine | Highest TV |
| --- | ---: | ---: | ---: |
| 512-token report prefix | 5/5 | >0.9999999998 | <0.000000069 |
| 2,048-token report prefix | 4/5 | 0.992678 | 0.189249 |
| 512-token essay request | 5/5 | 0.99999988 | 0.000925 |
| 2,048-token essay request | 5/5 | 0.99944076 | 0.025996 |

At 512 report tokens both references picked 1973, 7459, 8097, 6829 and
13. The four FP64 held-token losses were 0.00108139, 0.00185139,
0.00054782 and 0.00055244 nats. The raw prompt plus four held tokens
is included in the repository. Against this reference, GoAI at
256/512 physical rows reached maximum TV 0.89454/0.99359. The ordinary
and scale-modified b13435 paths both exceeded 0.998.

At 2,048 report tokens the CPU references themselves crossed the gates.
Their first different expert set appeared at block 2, position 1649.
The gap between ranks eight and nine was about 0.0000014 in FP32 and
0.0000012 in FP64. Forcing the HF expert selections in the FP64
calculation recovered all five HF top tokens and reduced maximum TV to
0.0000182. The autonomous FP64 prompt-last row was stable to 7.2e−14
when the four continuation tokens were removed from the same forward
pass. Report these reference controls with any comparisons at 2,048.

### Isolate precision after validating the reference

On the 512-token report, rounding only stored K and V to F16 in the HF
calculation preserved all five winners. Additionally rounding inputs,
expanded weights and outputs of the dense Q8_0 products to F16 changed
the second held prediction from 7459 to 8097, reproducing the stock
256-row GoAI winner. As a native control, expand the Q8_0 weights to
F32 one output-column panel at a time, keeping the maximum weight
scratch size fixed. Leave inputs and outputs in F32. All five top
tokens then matched the FP64 reference at both GoAI widths. The true
second token's loss fell from 2.2665/5.3507 nats at 256/512 rows to
0.0024/0.0030, near the 0.0018514-nat reference.

The prototype still missed the existing report cosine gate. Compared
with HF using matching F16 KV, minimum cosine was 0.97339/0.97838 and
maximum TV 0.000876/0.001460. Centering the logits also left cosine
below the gate. At the same 512-row width, single warmed requests rose
from 0.898 to 0.970 s at 512 tokens and 3.458 to 3.638 s at 2,048.
The narrower 256-row control rose from 1.065 to 1.183 s and 4.169 to
5.003 s. These tests retained one slot, an 8,192-token context and
disabled speculation and weight caching. The full F32 Q8 trial remains
a diagnostic.
