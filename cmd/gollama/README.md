# gollama

Run a local GGUF checkpoint through the GoAI scheduler. From the
repository root, install the command with `go install ./cmd/gollama`
or run it directly.

```sh
go run ./cmd/gollama \
  --model models/qwen35/Qwen3.5-9B-Q4_K_M.gguf \
  --alias qwen35 \
  --ctx-size 8192 \
  --parallel 4
```

The default address is `127.0.0.1:9931`. Set `--parallel 1` for one
generation slot. `--ctx-size` sets the total token capacity across slots.
With four contiguous slots, `--ctx-size 8192` gives each slot 2,048 tokens.
Supported Metal models share a paged token pool by default. Within that pool,
`--kv-unified-per-slot` limits each request independently. Use
`--kv-unified=false` for contiguous KV.

By default `--warmup` runs one token through the serving model before
the listener opens. This moves first-use work into startup for generation
and embeddings. Use `--no-warmup` to open the listener sooner. Calibration
is independent. To skip both stages, pass `--no-warmup --calibrate off`
when serving on Metal.

Use `--threads N`, `-t N`, or `LLAMA_ARG_THREADS` to set the Go runtime
worker limit for CPU work. The default (`-1`) leaves the runtime setting
in effect, including `GOMAXPROCS` when it is set in the environment.

```sh
curl -N http://127.0.0.1:9931/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen35",
    "messages": [{"role": "user", "content": "Say hello."}],
    "temperature": 0,
    "max_tokens": 16,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

The handler serves `/v1/models`, `/v1/chat/completions`, and `/v1/completions`,
plus `/health`. Enable Prometheus text at `/metrics` with `--metrics` or
`LLAMA_ARG_ENDPOINT_METRICS=1`. `GET /props` and `GET /slots` answer in
llama-server's format; `--no-slots` turns `/slots` off and `--props` accepts
`POST /props`, which, as in llama-server, changes nothing yet. gollama
schedules requests onto a shared pool, so `/slots` marks as many slots busy
as there are running requests. An OpenAI client can use the base URL
`http://127.0.0.1:9931/v1` and any nonempty placeholder API key.

These llama-server endpoints inspect prompts without generating:

| Endpoint | Reply |
|---|---|
| `POST /tokenize` | Token IDs of `content`. `add_special` adds BOS, `parse_special` (default true) reads control tokens in the text, `with_pieces` adds each token's text. |
| `POST /detokenize` | The text of `tokens`. |
| `POST /apply-template` | The prompt that a chat request would generate from, as text. |
| `POST /v1/chat/completions/input_tokens` | The number of prompt tokens of a chat request. |

The last two refuse messages with images or audio. `/chat/completions`,
`/models` and `/v1/health` are also served, as in llama-server.

With `--slot-save-path DIR` (`LLAMA_ARG_SLOT_SAVE_PATH`), gollama
serves llama-server's `POST /slots/{id}?action=save`, `restore` and
`erase`, with `{"filename": NAME}` for save and restore. Each request
takes an idle slot, preferring the one whose tokens share the longest
prefix with its prompt, as llama-server does. The slot keeps the
request's tokens. gollama keeps KV pages in a prefix cache shared by all
requests, not inside slots. So a gollama slot file holds the slot's
tokens, not its KV. `restore` evaluates them again, which puts their KV in
the prefix cache, and the next request with that prefix reuses it.
Restoring takes about as long as the original prompt. The answers report
`n_saved`, `n_written`, `n_restored`, `n_read`, `n_erased` and the
timings in llama-server's format. gollama refuses a file saved by
another model and files of llama-server. File names must be plain names
inside the directory.

`POST /completion` and `/completions` take and return llama-server's own
format; `/v1/completions` is the OpenAI one. Besides the sampling fields of the
other endpoints they take:

| Field | Effect |
|---|---|
| `prompt` | A string, an array of token IDs and strings, `{"prompt_string": ...}`, or an array of such prompts, which gives an array of replies. |
| `n_predict` | The most tokens to generate. As in llama-server, 0 evaluates the prompt into the cache and returns one token. |
| `n_cmpl` | Replies to each prompt, sampled with different seeds. |
| `n_indent` | Ends the reply before a new line with less indentation. |
| `t_max_predict_ms` | Ends the reply at the first new line after this time. |
| `grammar`, `json_schema` | Constrain the reply with a GBNF grammar or a JSON schema, with the schema keywords of `response_format`. |
| `logit_bias` | Also a list of `[token ID or text, bias]`; the bias `false` bans a token. |
| `n_probs` | Reports up to 20 candidates per token in `completion_probabilities`. |
| `return_tokens`, `timings_per_token` | Add the token IDs, and timings to each streamed event. |
| `response_fields` | Returns only these fields, such as `["content", "timings/predicted_n"]`. |
| `sse_ping_interval` | Seconds between pings in a silent stream; -1 turns them off. |

Some differences from llama-server remain. Text in `prompt` never becomes a
control token, as on `/v1/completions`. To send a rendered chat template, pass
the token IDs that `/tokenize` returns for it. Replies leave out `id_slot` and
`generation_settings`. `multimodal_data`, `min_keep`, `post_sampling_probs` and
`return_progress` are refused. `prompt_ms` includes the time in the queue.

Models with fill-in-the-middle tokens, such as Qwen2.5-Coder, also get
llama-server's `POST /infill` for editor completion. It takes `input_prefix`,
`input_suffix`, optional `input_extra` files (`{"filename", "text"}`), `prompt`
and the fields of `/completion` below, builds the same FIM prompt as
llama-server and replies in the `/completion` format. It accepts the requests
of the llama.vim and llama.vscode plugins. `--spm-infill` puts the suffix before the prefix. As in
llama-server, the FIM pad, repository and file markers end generation on
every endpoint.

For DeepSeek-V4 GGUF, automatic placement uses the CPU engine and tries
to map routed expert banks and Q8_0 attention projections on Metal.
Expert offload requires IQ1_S gate and up weights and IQ3_XXS down
weights. When all expert banks support the M2 Pro matrix kernels and
attention is mapped, [grouped expert prefill](../../docs/perf-notes-deepseek4.md#grouping-iq-expert-rows)
can use up to 256 prompt rows. CPU projection batches stay at 32 rows.
On Apple M2 devices, chunks of at least 16 rows can use mapped query and
output projections independently of the expert format. Both paths need
complete mapped pages. The startup log reports how many expert layers
and attention matrices were mapped. With attention matrices mapped,
Metal can also compute [shared-key attention](../../docs/perf-notes-deepseek4.md#shared-key-attention-on-metal)
for longer contexts during prefill and decode. Unsupported operations
stay on the CPU. Use `-ngl 0` for CPU arithmetic throughout. Metal reductions can
change near-tied token choices. The [four-layer measurements](../../docs/perf-notes-deepseek4.md#mapped-iq-experts-on-metal)
do not establish that the full checkpoint fits on a 32 GiB Mac.

On M2 Pro, the compact DeepSeek-V2-Lite decoder can use wider score tiles at
32,769–65,536 visible keys. The planner first fits the context, KV pool and
other reservations. With enough room it allows up to 128 MiB of additional
workspace per decoder, allocated on the first qualifying append. A tight
budget or a failed allocation keeps the smaller tile.

For long DeepSeek-V2 prompts, `--mla-cache reconstructed` stores each
head's rotated keys and values in contiguous F16 matrices owned by its
generation slot. Slots share model weights and batch their feed-forward
layers. This layout uses 270 KiB per cached token on DeepSeek-V2-Lite.
The default compact layout uses 30.4 KiB. On M2 Pro, the reconstructed decoder checks long prefill tiles on the GPU
and can use binary16 query/key operands wherever the leading query
features are already exactly representable. It keeps rotary features
and accumulation in float32. The planner accounts for the
selected layout when fitting context and concurrency. The reconstructed
layout can reduce time to first text and increase decode time. Rounding
the reconstructed values can change logits and generated text. Shared
pages and disk prompt caching use the compact layout.
[Serving measurements](../../docs/perf-notes-mla.md#reconstructed-kv-in-the-http-server).

Greedy steps on Metal need only the largest logit. For a Q6_K output head
the server keeps a copy of the two high bits of each weight, finds the few
tokens that can win, and computes exact logits only for them. The choice is
statistical and allows for an error of eight standard deviations. The plan
reserves the copy (326 MB for Qwen3.5-9B) if context, slots and prefill
width stay the same and the prompt cache loses at most an eighth. Requests
that sample, penalize or return log-probabilities use the full head. Pass
`--head-screen=false` to use it for every request.
[Measurements](../../docs/perf-notes-serving.md#greedy-steps-screen-the-output-head-december-23-2026).

Use `--fast-cached-attention` to allow alternative Metal reductions for
multi-token appends to supported F16 caches. On M2 Pro, compact DeepSeek-V2-Lite
prefill reconstructs K/V in 512-key tiles at 2,048–32,768 visible positions.
In this key range a single prompt can use 1,024 or 2,048 query rows per
GPU pass when the plan reserves that many rows. For example, use
`--fast-cached-attention -b 2048 -ub 2048` to request the larger width. The decoder uses complete wide tiles and can finish a 1,023- or
2,047-row tail in one pass when the scheduler reserves the last token for
sampling. Other remainders use the largest complete tile that fits, down
to the ordinary batching of up to 512 rows.
Streaming also applies to ordinary tiles with 321–512 queries. Per-head K/V
and softmax statistics request at most 5.25 MiB of command-local scratch.
Decoder activations grow with the physical width. Decode retains the compact
cache. Between 32,769 and 65,536 visible keys, a complete 1,024- or
2,048-row pass on the resident DeepSeek-V2-Lite geometry can keep the dense
first layer and the first routed layer in 512-row tiles. Each later layer
reconstructs its K/V tile once for all queries in the pass. Other long
appends can use key-blocked latent attention. The different accumulation
order can change logits, expert routing and generated
text, including greedy output. When reserving the last prompt token would split its remaining
queries into several GPU passes, a standalone request can sample that token
from a complete 1,024- or 2,048-row pass. The option defaults to off. Calibration entries
and disk-cache pages are specific to the selected mode.

Use `--load-mode auto|mmap|none` to choose checkpoint loading for the whole
model. `auto` tries a read-only mapping and falls back to buffered IO.
`mmap` requires a mapping for each shard. `none` reads each shard into
owned memory. Older llama-server scripts can use `--mmap` or `--no-mmap`
for `mmap` or `none`. The last command-line setting wins, followed by
`LLAMA_ARG_LOAD_MODE` and then `LLAMA_ARG_MMAP`. The deprecated direct I/O
and defragmentation switches produce notices. The server rejects `--mlock`
because it cannot guarantee locked pages.

Run `gollama --list-devices` without a checkpoint to list available offload
devices. Use `--device MTL0` to select the Metal device shown in the list.

Text generation and embeddings default to CPU when no Metal backend is
available. Use `--n-gpu-layers 0` or `--device none` to select CPU explicitly.
`--threads` controls the Go worker limit and `--parallel` sets the number
of independent CPU generation slots. CPU slots use private state per
request. CPU-only generation does not use a shared Metal KV pool.

For dense Q4_K and Q6_K models, the native CPU decoder can use
CPUQ8K to quantize activations. Rounding can change the highest-scoring
token. For a float32 activation control, build with `CGO_ENABLED=0`.
Use the [GGUF parity verifier](../../internal/benchcompare/ggufparity/README.md)
to compare both routes on the same token IDs.

The CPU decoder selects Phi-3 LongRoPE factors using the context available
to one slot. For example, `--ctx-size 512 --parallel 2` selects the profile
for 256 tokens, capped at the checkpoint's training context.

For Metal, use `--n-gpu-layers auto`, `--n-gpu-layers all`, or a layer count
covering the checkpoint's transformer blocks and output projection. For example,
`-ngl 99` fully offloads a 36-block model. Splitting whole transformer
blocks between CPU and GPU is unsupported.

For a `qwen35moe` GGUF, use `--n-cpu-moe 4` (`-ncmoe 4`) to run routing
and selected experts on the CPU in the first four transformer blocks.
Use `--cpu-moe` (`-cmoe`) for every target block. The environment
variables are `LLAMA_ARG_N_CPU_MOE` and `LLAMA_ARG_CPU_MOE`. A count
of zero keeps all experts on Metal. A count above the target depth
selects all target blocks. Attention, recurrent state, shared experts,
and any embedded draft remain on Metal.

For nonconsecutive blocks, use `--override-tensor` (`-ot`) or
`LLAMA_ARG_OVERRIDE_TENSOR`. For example, this places the routed experts
and router of blocks 1, 7, 19 and 31 on the CPU.

```sh
-ot '^blk[.](1|7|19|31)[.]ffn_(gate|up|down)_exps[.]weight$=CPU'
```

Patterns use Go regular expressions and match against GGUF tensor names.
Repeat the flag or separate rules with commas. The rules combine with
`--n-cpu-moe`. Each selected block needs all three routed projections.
Unmatched patterns, partial groups, draft blocks, other tensors and
buffer types other than CPU are rejected. The router moves with its group.

A `qwen35moe` model that does not fit into memory starts with an expert
cache. Every layer keeps as many routed experts in Metal memory as fit
next to a 32K context, or the context that you set, and reads the others
from the GGUF when a token selects them. No expert is skipped or
replaced. The startup log names the number of experts per layer.
`--moe-cache-mib N` (`LLAMA_ARG_MOE_CACHE_MIB`) sets the memory for the
experts instead, and `--moe-cache-mib 0` refuses models that do not fit.
Unless you set `--parallel`, such a model serves one request at a time.
With `--metrics`, `goai_expert_hits_total`, `goai_expert_misses_total`,
`goai_expert_read_bytes_total` and `goai_expert_read_wait_seconds_total`
show how well the cache works. See the
[measurements](../../docs/perf-notes-expert-cache.md). The cache cannot be
combined with `--cpu-moe` and similar options.

Qwen4 models (`qwen4exp`) need macOS and the shared binary16 KV pool. For
a sharded model, pass the first file to `--model`. Their n-gram table, more
than 10 GiB in Qwen4-35B-A3B, stays on the SSD: the server reads the 16
rows of each token from the GGUF, and during a long prompt the rows of the
next chunk while Metal computes the current one. The startup log and
`model_weight_bytes`, `disk_weight_bytes` in `/props` list both parts.
With `--metrics`, `goai_ngram_rows_total`, `goai_ngram_read_seconds_total`
and `goai_ngram_read_wait_seconds_total` count the reads and the time that
the model waited for them. See the
[measurements](../../docs/perf-notes-qwen4.md). Images, MTP, LoRA adapters,
control vectors, `--cache-disk`, Q8 KV and experts outside Metal memory are
not supported with Qwen4.

On an M2 Pro, `--cpu-prefill` shares long prompts between Metal and the CPU.
The CPU's matrix units compute a quarter of each feed-forward layer's gate and
up projections, so the first token arrives 1.07 to 1.09 times as fast on
Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B. It applies to dense Qwen3.5 and
Llama-style models with Q4_K weights and to prompt batches of at least 512
tokens. Decoding is unchanged. Logits can differ slightly, and the CPU is busy
while a prompt is read. See the
[measurements](../../docs/perf-notes-serving.md#sharing-long-prompt-batches-with-the-cpu-december-24-2026).

For a dense model, use `--n-cpu-ffn 8` (`-ncffn 8`, `LLAMA_ARG_N_CPU_FFN`)
to keep the gate, up and down weights of the first eight transformer
blocks on the CPU. The CPU computes those blocks' feed-forward layers.
Attention, the KV cache and all other blocks stay on Metal. A count
above the model depth selects every block. This applies to dense
SwiGLU models served by the batched Metal decoder, such as Llama, dense
Qwen2 and Qwen3, and Granite. MoE models use `--n-cpu-moe` instead.
LoRA adapters cannot be combined with it.

This can help when the complete model fits in RAM but exceeds the
Metal working set. Every CPU layer synchronizes with Metal. Leave
these flags unset for faster decoding when the model fits. Startup
reports the CPU weight size and accounts for it against free host RAM.
Changing placement selects a separate calibration cache entry.

Llama, dense Qwen2 and Qwen3, Granite, Phi-3, and Qwen3.5 reuse matching prefixes in idle decoder slots. Responses report reused tokens in `usage.prompt_tokens_details.cached_tokens`.

Use `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, and `--seed` to set sampling defaults. For example, `--temp 0 -n 128` gives greedy completions with a default output budget of 128 tokens. `--n-predict` defaults to `-1` and uses the remaining context. Fields provided in an HTTP request override the corresponding server defaults.

Like llama-server, gollama applies the temperature after the other filters: top-k, typical, top-p, min-p and XTC see the unscaled distribution. This is the default order. `--samplers` picks another one, and filters that it does not list are off:

```sh
--samplers 'top_k;top_p;temperature'
--sampler-seq kpt                     # the same, one letter per filter
--samplers 'min_p;adaptive_p' --adaptive-target 0.5
```

The names are `penalties`, `dry`, `top_n_sigma`, `top_k`, `typ_p`, `top_p`, `min_p`, `xtc`, `temperature`, `infill` and `adaptive_p`, and the default is `--sampler-seq edskypmxt`. Without `temperature`, `--temp` has no effect. `adaptive_p` prefers tokens whose probability is near `--adaptive-target`, always as the last step. A request can set `samplers` to an array of names or a string of letters, and `adaptive_target` and `adaptive_decay`. Unknown names are an error.

`infill` (letter `i`) is for editor completion, after `top_k` and `top_p`: `--samplers 'top_k;top_p;infill;temperature'`. It ends the text when the end is likely enough, counts tokens that begin with the same text together and drops unlikely ones, as in llama-server.

Requests can also set llama-server's fields for each filter: `typical_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `dynatemp_range`, `dynatemp_exponent`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and `dry_sequence_breakers`. The server's options are the defaults.

Orders that only leave filters out, or that move the temperature before the filters, keep the fast sampling paths on Metal. Other orders, `infill` and `adaptive_p` read the scores of the whole vocabulary on the CPU for every token. With `top_p` first, Gemma 3 1B (262,144 tokens of vocabulary) decodes 71 instead of 125 tokens/s on an M2 Pro. Larger models lose less, because the cost per token stays the same.

gollama renders chat templates natively. It detects the renderer from the
GGUF's Jinja template. `--chat-template` selects a family by name (such as
`chatml`, `llama3`, `qwen3`) or takes Jinja source, and
`--chat-template-file FILE` reads Jinja source from a file. gollama detects
the family from that source the same way and refuses a template no native
renderer matches; it never executes the Jinja itself.

Use `--reasoning on|off|auto` to set the default thinking mode for chat.
The default `auto` enables thinking when the chat template supports it.
Requests can override the mode with `reasoning_effort` or
`chat_template_kwargs.enable_thinking`. `reasoning_effort` `none` or `off`
turns thinking off; other levels also reach templates that define effort
levels: Qwen3.8 renders its `xhigh` (default), `medium` and `low`
instructions and refuses other levels, as llama-server does.
`--reasoning-effort LEVEL` (`LLAMA_ARG_REASONING_EFFORT`) sets the level for
requests without one and, like llama-server's option, leaves the thinking
mode alone; `default` keeps the template's default.
`--reasoning-budget N` (`LLAMA_ARG_THINK_BUDGET`) limits a thinking block to
N tokens, counting a newline the prompt adds after the opening tag, as
llama-server does: once they are spent, gollama finishes the current
character and forces `--reasoning-budget-message` (`LLAMA_ARG_THINK_BUDGET_MESSAGE`)
followed by the closing tag. `0` closes the block at once and `-1` (the
default) leaves it unrestricted. Requests override both with
`reasoning_budget_tokens` (or `thinking_budget_tokens`) and
`reasoning_budget_message`.
`--skip-chat-parsing` (`LLAMA_ARG_SKIP_CHAT_PARSING`) returns everything the
model writes as `content`, as llama-server does: the prompt still declares
tools and opens thinking, but replies are not split into `reasoning_content`
or parsed into `tool_calls`, and `reasoning_format` is ignored.
Like llama-server, replies leave out generated control tokens such as
`<|im_start|>` unless `--special` (`-sp`) is given; the reasoning and
tool-call markers the chat parser reads always stay.
Like llama-server, gollama keeps assistant reasoning from earlier turns in
the prompt, also for Granite 4.2, whose template drops it by default.
`--no-reasoning-preserve` (`LLAMA_ARG_REASONING_PRESERVE=0`) drops reasoning
before the last user message on Qwen3.8 and Granite 4.2, and a request's
`chat_template_kwargs.preserve_reasoning` overrides either.

Chat replies return a thinking block in `reasoning_content`, as llama-server
does; streamed replies send it as `reasoning_content` deltas. Use
`--reasoning-format none` (or `LLAMA_ARG_THINK=none`, or a request's
`reasoning_format`) to leave it in `content`. `deepseek` and `deepseek-legacy`
behave like `auto`, as in llama-server b13171. Clients can send an earlier
turn's `reasoning_content` back on assistant messages.

When a chat request ends with an assistant message, gollama continues that
message, as llama-server does: the prompt ends after its text, and the reply
repeats it before the generated text (streamed deltas carry only the new text).
An assistant message with only `reasoning_content` continues the thought.
`--no-prefill-assistant` renders it as a complete turn instead. Requests can
send `continue_final_message` with `add_generation_prompt: false`, or
`add_generation_prompt: false` alone to render the conversation without an
assistant opener.

The default `--speculative auto` uses adaptive prompt lookup. On Metal it also serves requests that sample, use penalties, biases or a JSON schema: the request's own sampler checks each draft, so the distribution of the output stays the same. A fixed seed can still give a different text than with `--speculative off`, because rows that are evaluated together round differently. Requests for log probabilities decode without drafts. Metal can verify drafts from several active slots in one batch, within the row budget. Calibration compares ordinary and adaptive decoding at 1, 4, 8, 16 and 32 streams when the time, row and KV budgets permit. Lookup pauses at the first slower or mismatched width with proposals. With no such result, a measured win at 16 or 32 streams keeps lookup enabled through that width. The fallback pauses lookup at sixteen active requests. Set `--speculative prompt-lookup` to skip adaptive gating or `--speculative off` to disable speculation. A request can opt out with `"speculative": false`. Responses with drafts include accepted and rejected prediction token counts in `usage.completion_tokens_details`.

Coding agents show files with line numbers, and the model writes them back
without. Prompt lookup therefore also copies from the prompt's numbered lines
with the numbers removed: at least three lines counting up by one, each number
followed by a tab, `→`, `:` or `|`. This applies to text and chat prompts, not
to prompts sent as token IDs or to the fixed n-gram modes below.

With `--spec-type ngram-simple`, the scheduler looks for the most recent
earlier match of a fixed suffix. Set `--spec-ngram-simple-size-n` for the
suffix length (default 12) and `--spec-ngram-simple-size-m` for the maximum
continuation (default 48). Both take 1 through 1024. The history must
contain more than N + M + 1 tokens before the latest sample, and the
match must have at least N tokens available to copy. M below N disables
proposals. At most 47 draft tokens fit beside the sampled token in a
48-row verification batch. Concurrent requests share those rows.

`--spec-ngram-simple-min-hits` requires a positive count of earlier
matches (default 1). GoAI enforces this threshold. llama-server b13417
parses the option but its simple matcher only uses N and M.

With `--spec-type ngram-map-k`, each greedy request indexes fixed-length
keys as its history grows. Set `--spec-ngram-map-k-size-n` for the key
length (default 12), `--spec-ngram-map-k-size-m` for the continuation
length (default 48) and `--spec-ngram-map-k-min-hits` for the minimum
number of earlier matches (default 1). The same size and verification
limits apply as for `ngram-simple`. The index prefers the latest complete
prompt match and checks the actual token IDs before copying. A rejection
shortens future drafts for that key. The index holds up to 262144 keys
per request and resets on a context shift.

GoAI enforces the hit threshold. The b13435 llama-server key-only matcher
parses it but returns a proposal before checking the threshold.

Use `--spec-type ngram-map-k4v` when a key can have several continuations.
Set `--spec-ngram-map-k4v-size-n`, `--spec-ngram-map-k4v-size-m` and
`--spec-ngram-map-k4v-min-hits` with the same defaults and ranges as
`ngram-map-k`. GoAI counts eligible earlier key occurrences, tracks
the first four distinct continuations and drafts the most frequent
one only if it occurs at least twice as often as the others combined.
A rejection shortens future drafts of that continuation alone.
The target decoder still verifies every proposal.

The proposal sequence can differ from llama-server b13435. Its
[matcher](https://github.com/ggml-org/llama.cpp/blob/b13435/common/ngram-map.cpp)
counts lookups toward the hit threshold and copies from the matched
position after voting. In a list, GoAI prioritizes `ngram-simple`,
then `ngram-map-k`, `ngram-map-k4v` and `ngram-mod` in that order.
Other n-gram modes use the native variable-length lookup.

With `--spec-type ngram-mod` or `--spec-default`, each greedy request
indexes the next token after each matching suffix. The newest occurrence
wins. Each predicted token advances the suffix to predict the next token.
Use `--spec-ngram-mod-n-match` for the suffix length (default 24, range
1–1024), `--spec-ngram-mod-n-min` for the minimum chain length (default
48) and `--spec-ngram-mod-n-max` for the maximum (default 64). Both
lengths accept 0–1024. A zero maximum disables proposals. A chain
reaching the maximum qualifies even if the minimum is larger.

GoAI checks the minimum before trimming a proposal to the available
verification rows. A full window can verify 47 guesses alongside the
sampled token. The index is private to each request, checks matching
token IDs and holds up to 262144 keys. It clears on a context shift
or after five consecutive windows with less than 25% acceptance.
[llama-server b13435](https://github.com/ggml-org/llama.cpp/blob/b13435/common/speculative.cpp)
shares its prediction table across sequences.

Use `--speculative mtp` with a Qwen3.5-family GGUF that embeds a next-token-prediction head. Metal drafts one token per eligible slot and verifies the drafts together. Matching idle slots retain both the target and draft prefix state. Saturated batches with sixteen active requests use ordinary decoding.

The scheduler times drafted cycles against ordinary steps, separately for each number of active streams. A request that falls six ordinary steps behind continues without drafts. After three such requests in a row, new requests skip MTP as well, until a probe after 2,048 generated tokens; each failed probe doubles that distance. `goai_mtp_pauses_total` in `/metrics` counts the stopped requests.

Use `--spec-type draft-simple -md FILE` or
`--speculative draft --spec-draft-model FILE` for a separate Metal draft.
`--spec-draft-hf owner/repo[:quant]` (`-hfd`) downloads the draft from
Hugging Face like `--hf-repo`, for example
`-hfd ggml-org/Qwen3-0.6B-GGUF:Q4_0` for a Qwen3-8B target.
The draft must be an attention-only model with compatible token IDs.
The planner reserves its weights, workspace and one KV slot alongside
the target. When sizing context automatically, the planner preserves
the target's minimum context before extending the draft. Generation
continues on the target alone once the draft context is full.
Changing the draft checkpoint, KV type or prefill limit selects a
separate calibration entry because the reservation can change how
many target slots fit. A lone greedy request can propose up to `--spec-draft-n-max`
tokens (default 3). The draft stops when a token's probability among
its top ten falls below `--spec-draft-p-min`. Proposals shorter than
`--spec-draft-n-min` are discarded. The target verifies the remaining
proposals and the draft rolls back rejected tokens.

Set `--spec-draft-type-k q8_0 --spec-draft-type-v q8_0` (`-ctkd`, `-ctvd`)
to store the separate draft’s KV in 32-token Q8 pages. The default is
`f16`. Setting either flag selects both caches. When both are set, they
must agree. The target’s `--kv-type` is independent. The corresponding
environment variables are `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` and
`LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V`.

Use `--spec-draft-n-ubatch N` or `LLAMA_ARG_SPEC_DRAFT_N_UBATCH` to
limit how many prompt tokens the separate draft processes in one pass.
Zero inherits the target prefill chunk. The Metal decoder caps each
pass at 512 rows and the draft context length. Smaller values can save
workspace at the cost of more passes. If the two models cannot fit at
the initial automatic prompt size, the planner retries smaller batches.
It checks both workspaces before widening a measured batch. Positive
microbatch overrides still apply. The startup plan reports the limit.

The draft always runs whole on Metal. `--spec-draft-ngl` (`-ngld`,
`LLAMA_ARG_N_GPU_LAYERS_DRAFT`) accepts `auto`, `all` or a count that
covers every draft block and the output layer, and `--spec-draft-device`
(`-devd`) accepts `MTL0`. `-ngld 0`, smaller counts and `-devd none`,
which would keep draft layers on the CPU, are refused.

Concurrent requests and requests beyond the draft context use ordinary
target decoding. The server reports the draft reservation at startup.
Passing `-md` alone leaves drafting disabled. A large draft can reduce
throughput, so compare with `--spec-type none` on your own prompts.

Requests support one output, text prompts, token arrays for text completions, temperature, top-p, frequency and presence penalties, seed, token budgets, and up to four stop strings. Qwen3.5, Qwen3.8 and [Nemotron Nano 4B](../../docs/nvidia-models.md#nano-function-calls) chat templates also accept function declarations and tool results. The server buffers responses to tool-enabled requests through parsing, then sends any function call deltas. Chat completions support `json_object` and the GoAI JSON Schema grammar subset through `response_format`. Chat completions report log probabilities with `logprobs: true` and `top_logprobs` (at most 20), text completions with `logprobs: N`, in llama-server's format: `logprobs.content` lists each token's `id`, `token`, `bytes`, `logprob` and `top_logprobs`. The scores come from the model's logits before sampling, and CPU-only serving (`--device none` or `-ngl 0`) does not report them. Unsupported options return HTTP 400.

Use `--host` and `--port` to change the address and `--api-prefix` to mount
the routes under a prefix. Pass a comma-separated list of bearer tokens
with `--api-key` or `LLAMA_API_KEY`. Use `--api-key-file` or
`LLAMA_ARG_API_KEY_FILE` for one token per line, with blank lines and lines
starting with `#` ignored. The server accepts tokens from both sources.

For a rolling restart on macOS, Linux or supported BSD systems, start
both instances with `--reuse-port` (or `LLAMA_ARG_REUSE_PORT=1`) and
the same TCP address. Keep authentication, TLS and model settings
consistent across instances. Each instance loads its own model and
maintains its own KV cache. The OS chooses a listener for each new
connection. Existing connections stay with their original server.
Use the flag on the public router or single-model listener only.
Router workers keep exclusive loopback ports. Unix sockets reject it.

Browsers on other origins cannot read gollama's replies by default: it sends
no CORS headers unless `--cors-origins` is set. This differs from
llama-server, whose default `*` lets any website read a local server's
replies. `--cors-origins` takes a comma-separated list of origins
(`https://app.example`), `*` for any origin, or `localhost` for same-origin
requests only. With a list or `localhost`, gollama rejects with HTTP 403
the browser requests llama-server rejects: cross-origin requests from other
origins, cross-site requests without an `Origin`, and requests that reach a
loopback address under another host name (DNS rebinding). Clients such as
curl and the OpenAI SDKs send no `Origin` and pass. `--cors-methods`,
`--cors-headers` and `--cors-credentials`/`--no-cors-credentials` set the
preflight answer. Preflight requests are answered before the API key check.

`--override-kv KEY=TYPE:VALUE,...` replaces GGUF metadata before the model
loads, as in llama-server: types `int`, `float`, `bool` and `str`, entries
separated by commas, and a quoted entry may contain commas. A value takes
the type of the value it replaces; a mismatched type, an integer outside that
type's range and a malformed number are errors. The RoPE options below win
over an override of the same key.

`--rope-freq-base N` (or `LLAMA_ARG_ROPE_FREQ_BASE`) replaces the model's
RoPE base frequency, as in llama-server. For llama, qwen2, qwen3, granite and
phi3 models, `--rope-freq-scale N` (or its inverse, `--rope-scale 1/N`) sets
linear position interpolation and `--rope-scaling none|linear|yarn` replaces the model's scaling
type. YaRN, from the GGUF or `--rope-scaling yarn` with `--rope-scale N`, works for
llama, qwen2, qwen3 and granite models. `--yarn-orig-ctx`, `--yarn-beta-fast` and
`--yarn-beta-slow` replace the model's values; as in llama-server they only act
under YaRN and `--yarn-attn-factor` has no effect there. gollama supports
`--yarn-ext-factor` only at its defaults: 1 with YaRN, 0 without.

Serve HTTPS with `--ssl-key-file` and `--ssl-cert-file` (or
`LLAMA_ARG_SSL_KEY_FILE` and `LLAMA_ARG_SSL_CERT_FILE`), both PEM files.
gollama reads them before loading the model and accepts TLS 1.2 or newer.

`--timeout N`, `-to N`, or `LLAMA_ARG_TIMEOUT` sets how many seconds one read
from or one write to a client may take. The default is 3,600 seconds, and `0`
disables the limit. As in llama-server, the time restarts with each read or
write. A request may wait or stream for longer than this.

During streaming generation, gollama flushes an empty SSE comment
after 30 seconds without an event, including while waiting for the
first token. Set `--sse-ping-interval N` or `LLAMA_ARG_SSE_PING_INTERVAL`
to change the interval in seconds. Zero or a negative value disables
keepalives. Comments do not count as tokens or extend the HTTP deadline.

## Anthropic Messages API

`POST /v1/messages` and `POST /v1/messages/count_tokens` accept requests of
Anthropic's Messages API, so its clients can use a local model. Point their
base URL at `http://127.0.0.1:9931` without `/v1`; an API key may come in the
`X-Api-Key` header.

| Field | gollama |
|---|---|
| `system`, text, `tool_use`, `tool_result` | As in a chat request. Tools need a template that supports them. |
| `thinking` | `enabled` and `adaptive` turn thinking on, `disabled` turns it off, and `budget_tokens` limits it. Templates without a thinking mode ignore the field. |
| `output_config.effort` | The closest level of the template. |
| `output_config.format` | A JSON schema for the reply, not together with tools. |
| `max_tokens` | Shortened to the room left in the context. |
| `image` blocks | One per request, with `--mmproj`. |
| `extra_params` | Fields of the chat endpoint such as `min_p`, as in llama-server. |

Unknown fields are ignored here, because clients send many that need no
action. gollama refuses server tools such as web search, documents, images in
tool results, and `tool_choice` `any` and `tool`. Signatures of thinking
blocks are empty. With tools, a streamed reply arrives in one piece at the end.

## OpenAI Responses API

`POST /v1/responses` accepts requests of OpenAI's Responses API and streams
its documented events. `POST /v1/responses/input_tokens` counts the prompt
tokens. Both also work without `/v1`.

| Field | gollama |
|---|---|
| `instructions`, `system` and `developer` messages | Those before the first other item become one system message. |
| `input` | Text, messages, reasoning with readable content, `function_call` and `function_call_output`. One image per request, with `--mmproj`. |
| `tools` | Functions. Other types, such as web search and custom tools, are not shown to the model, as in llama-server. `strict` is not enforced. |
| `reasoning.effort` | The closest level of the template. Templates without a thinking mode ignore it. |
| `text.format` | `text`, `json_object` or `json_schema`, the last two not together with tools. |
| `max_output_tokens` | Shortened to the room left in the context. |
| `extra_params` | Fields of the chat endpoint such as `min_p`, as in llama-server. |

gollama stores no responses: it refuses `previous_response_id`,
`conversation` and `background`, so send the whole input each time. It ignores
unknown fields. With tools, a streamed reply arrives in one piece at the end.

## What gollama chooses for you

On Metal, `gollama -m model.gguf` sizes the context and KV pool from the
checkpoint, the Metal working-set limit, and available host memory.
`--parallel -1` enables adaptive admission and `--ctx-size 0` lets the planner
choose the context. A positive `--parallel` fixes the slot count.

By default, `--cont-batching` (`-cb`) lets the batch scheduler process
incoming prompts while other requests generate tokens. Use
`--no-cont-batching` (`-nocb`) to defer prompt work while a stream is
ready to decode a generated token. This can reduce pauses in an active
stream at the cost of a longer wait for new requests. A stalled reader
does not block prompt processing. `LLAMA_ARG_CONT_BATCHING` sets the
default, for example `off`. The last explicit switch wins.

Startup reports the plan and its reasons. `GET /props` returns llama-server's
fields (slot count, context limit, model, chat template, endpoints) and
`goai_plan` using the same API prefix and authentication as
the completion routes. To print the plan as JSON and exit, run
`gollama -m model.gguf --calibrate only`.

- `--calibrate auto` uses compatible saved measurements and calibrates on a
  cache miss. `--calibrate force` refreshes measurements. `--calibrate off`
  plans from the model and bandwidth estimates. For batched recurrent
  models, that estimate includes reading and writing each active stream's
  state. `GOAI_CALIBRATE` sets the default mode, and `--calibrate-budget`
  defaults to `20s`. Each time budget has its own cache entry so a short
  probe cannot limit later starts with a longer budget. Equivalent durations
  such as `5s` and `5000ms` share an entry.
- Explicit `--batch-size` and `--ubatch-size` limits bound calibration
  probes and automatic slot counts. The probe also limits rows to the
  workspace that fits after reserving weights, state, whole KV pages
  and the host margin. Only the remaining budget can go toward testing
  expanded weights. The cache key uses the explicit row limit. With `--ubatch-size 0` (or `LLAMA_ARG_UBATCH=0`), gollama
  sizes the prompt batch automatically and reuses the same calibration
  as when the option is omitted. A separate `--batch-size` still applies.
  A fixed `--parallel` still reserves the requested slots, while
  each iteration stays within the token budget. Mixed steps can use
  the rows left after active decodes.
- Only automatic speculation benchmarks prompt lookup against ordinary
  decoding. Fixed modes such as `--speculative off` skip that comparison.
  Each speculation mode has its own calibration cache entry. For example,
  `--spec-type none` and `--speculative off` use the same measurements.
- Clean measurements are cached under `goai/calibration/v1` in the OS user
  cache directory. When the GPU starts out busy, the planner uses provisional
  estimates and will try again on a later start. On clean shutdown, an
  uncontended server merges only mature timings that changed during its
  session. On macOS and Linux, writers lock the calibration directory
  while merging and replacing records. Reads remain lock-free. If two
  servers update the same timing bucket, the last writer wins.
- With automatic shared KV sizing, each cache hit checks live memory first.
  The planner keeps the calibrated pool size when the extra space is at
  most 1 GiB and at most one sixth of the saved pool. It takes the larger
  fit if that enables the full trained context or an additional full
  request. When the trained context still exceeds the recovered pool,
  the planner leaves up to 64 MiB free if the gain still clears the
  threshold. When a larger gain would raise an already sufficient pool,
  it leaves up to 768 MiB of headroom for fluctuations between starts.
  Memory loss immediately reduces the limit when necessary.
  Explicit pool, context and fit constraints take precedence.
- On M2 Pro, eligible paged MLX4 expert models measure the mixed step
  before trying a 512-row prefill pass. A calibrated plan can use 512
  rows for concurrent prompts and retain 256-row projections for a
  lone prompt. The narrower width protects the original routing choices
  on lone requests. See `goai_plan.solo_prefill_batch` in `/props` for
  the optional lower limit. Explicit `--ubatch-size` takes precedence.
- When calibration only measures a 256-row standalone prefill, the M2 Pro
  planner keeps its 512-row default for non-routed paged models if the
  same context and slots still fit. Qwen4 may give up 1/16 of the context. Explicit batch settings and comparisons
  between measured sizes take precedence. Mixed prompt/decode batches use
  their own stall budget.
- Qwen3.5 MoE models prefill in 512-row chunks. While no other request
  runs, up to four chunks share one pass over the expert weights, which is
  faster and leaves the output unchanged. A request that arrives during
  such a pass can wait about two seconds longer for its first token on an
  M2 Pro, so passes stay short for a minute after requests overlapped.
  `--ubatch-size` or `--batch-size` turns the shared passes off.
- With `--calibrate off`, a paged dense Llama model on M2 Pro can use
  up to 112 mixed prompt rows when its mapped Q4_K gate, available
  scratch and estimated bandwidth permit it. The estimate leaves half
  the stall budget for attention and scheduling. Otherwise the fallback
  remains at most 32 rows. Dense batches can count active decode rows
  inside a projection tile to avoid opening another tile.
- Long-context calibration divides available KV pages among the streams
  in each probe. If the full probe cannot fit, GoAI can measure a shorter
  context when it has room for at least twice the short probe's context.
- Adaptive serving refines its decode estimate after 32 ordinary iterations in a
  width and KV-context bucket. This includes grouped prompt lookup when
  it finds no draft and runs ordinary decoding. An uncontended clean
  shutdown saves those estimates.
  Serious thermal pressure limits new admissions to half the planned slots.
  Critical thermal pressure permits one request at a time as existing streams finish.
  `/props` reports the live admission cap and the number of measured buckets.
- The paged Metal KV pool commits additional storage in page-aligned extents
  up to 256 MiB. macOS memory warnings pause new extents, and the scheduler
  can continue from committed pages until pressure clears. If those pages run
  out, the newest requests go back to the queue. The last running request waits
  up to five minutes for the warning to end and then fails.
- On M2 Pro, the scheduler can [start short prompts first](../../docs/perf-notes-omlx.md#short-prompts-beside-long-inputs)
  when independent cold requests arrive alongside inputs of at least
  384 tokens. Short prompts span 2–65 tokens on dense Qwen3.5 Q4_K
  2B and 9B, and 33–65 tokens on 9B MLX4. This also applies
  to balanced mode. A long prompt can yield one prefill pass. After
  recent concurrency that included a short request, a cold long
  prompt can wait up to 500 µs for peers.
- `--profile balanced|latency|first-response|throughput` selects the admission policy.
  The latency profile admits another request only when its estimated batch
  rate retains at least 98% of the single-stream rate at the shortest
  request’s context. `--min-stream-tps` replaces that relative target with
  an absolute per-stream rate.
  The first-response profile uses balanced admission limits and
  gives one short request in a cold burst a head start. It applies
  on M2 Pro with at least four slots, a 512-row budget and up to
  eight output tokens. For dense Qwen3.5, it covers 65–128 input
  tokens on 9B MLX4 and 65–96 on 2B and 9B mapped Q4_K.
  See the [GGUF measurements](../../docs/perf-notes-omlx.md#first-response-on-mapped-q4_k-models).
  Use it when the first reply matters more than typical client latency.
  Other clients can wait longer. When 7–15 remaining prompts
  request at most two outputs each and require two well-filled
  passes, the scheduler finishes the first half before the second.
  This can reduce median latency at the cost of a later last reply.
  See the [burst measurements](../../docs/perf-notes-omlx.md#prioritizing-the-first-response).
  With at least eight slots and a 512-row prefill budget, the
  throughput profile can collect two passes of cold 65–128 token
  prompts on dense Qwen3.5-9B MLX4. A lone request may wait up to
  500 µs for peers. A confirmed burst can wait up to 3 ms from
  the first arrival. This can delay the first client's response
  while reducing the time until everyone has text.
- In the other profiles `--min-stream-tps` (10 by default) also paces
  prompts. When long prompts keep the average decode step above that rate
  for longer than a short burst, every second step reads no prompt rows.
  An explicit `--parallel` turns this off.
- `--fit on|off` controls fitting for automatic context selection.
  A plan uses the smaller of the Metal working set and the host memory
  the OS can reclaim without paging out other processes, which includes
  the file cache. It leaves 1 GiB of that unused by default, as llama.cpp
  does. `--fit-target` sets this margin in MiB, and `--fit-ctx` sets
  a minimum automatic context in tokens. Fit settings have separate
  calibration entries because they can change the number of slots that
  fit during a probe. Removing a large minimum context lets the next
  start measure wider batches. An explicit `--fit-target 0` removes the
  automatic safety margin.
- `--kv-type q8` stores the shared
  KV pool as signed bytes with one binary16 scale per 32 channels, so the
  same memory holds about 1.88 times as many tokens as binary16. Dense
  models and Qwen3.5 support `--parallel` and the in-memory prompt cache.
  A separate draft defaults to binary16 KV. Only dense models support
  `--cache-disk`. With `--no-kv-unified`, Qwen3.5
  instead keeps one contiguous Q8 slot. Q8 can change logits and generated
  text; binary16 KV remains the default.
- `--kv-type q8q4` keeps the Q8 keys and stores the values in four bits,
  with a binary16 step and minimum per 32 channels. The same memory holds
  about 1.26 times as many tokens as Q8 and 2.37 times as many as binary16.
  It needs the shared KV pool, supports the same models and changes logits
  more than Q8 does ([measurements](../../docs/perf-notes-kv-q4-values.md)).
  gollama never selects it on its own.

### The first request after a pause

macOS drops the GPU mappings of a model that has been idle for a few
seconds, and the next request then waits while it restores them: 240 ms
for an 18 GiB model on an M2 Pro. gollama avoids this on Metal. For five
minutes after the last request, the GPU reads one byte of every weight
twice a second, which cost 0.6 mW of GPU power and one percent of a CPU
core in our [measurement](../../docs/perf-notes-calibration.md#keeping-an-idle-model-mapped).
`--keep-warm N` changes the time in seconds and `--keep-warm 0` turns it
off. Regardless of N it stops on battery power, in low power mode, under
memory pressure and when the machine is hot, until the next request.

### The first token after a tool call

Many clients return a tool result without the model's reasoning. The next
prompt then differs from the generated tokens, and the server has to read
the last reply again. On Metal, gollama reads it while the tool runs. With
Qwen3.5-9B on an M2 Pro and a tool that took five seconds, the first token
came after 80 ms instead of 3.3 s
([measurement](../../docs/perf-notes-serving-agent.md#the-next-prompt-while-a-tool-runs)).
Any request goes first. It waits for the step in progress, which cost
0.27 s with Qwen3.8-27B.

The first tool call of a conversation gains nothing, because gollama first
has to see whether the client returns the reasoning. The work also stops
under the conditions listed above for `--keep-warm`.
`--tool-prefill=false` turns it off.

## llama-server command lines

gollama recognizes the option spellings and argument counts in the
`llama-server` b13435 help output. Each option falls into one of four
groups that describe its startup behavior:

- **Implemented.** Model sources, context, slots, batching, fit, sampling
  defaults (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--typical`,
  `--top-n-sigma`, `--xtc-probability`, `--xtc-threshold`,
  `--dynatemp-range`, `--dynatemp-exp`, the penalties, `--repeat-last-n`,
  the `--dry-*` options, `--logit-bias`, `--mirostat`, `--mirostat-lr` and
  `--mirostat-ent`), a default
  grammar (`--grammar`, `--grammar-file`, `--json-schema`,
  `--json-schema-file`), API keys, [logging](#server-logs) and the endpoints. A request's own
  `logit_bias` replaces the default bias, and a JSON `response_format`,
  active tools or `ignore_eos` replace the default grammar. `--spec-type none`,
  `draft-simple`, `draft-mtp` and `ngram-*` set `--speculative off`,
  `draft`, `mtp` and `prompt-lookup`. `--cache-type-k`/`--cache-type-v` `f16` or `q8_0` set
  `--kv-type`; K and V must match, except that `q8_0` keys accept `q4_0`
  values (`--kv-type q8q4`).
- **No effect.** Options that only tune CPU placement, log colors, the web UI or
  caches gollama manages itself (for example `--flash-attn`, `--threads-batch`,
  `--log-colors`). gollama starts and prints one line per
  such option saying why it has no effect.
- **Default only.** Options gollama supports only at llama-server's default,
  such as `--moe-cache-cpu-share 0`. Other values are refused.
- **Refused.** Options that would change the generated text or need a missing
  feature, such as `--rpc`. gollama exits with the reason and, where one
  exists, the alternative (for example a per-request `response_format`).

Mirostat modes 1 and 2 apply temperature followed by adaptive sampling.
They bypass the regular truncation and repetition penalties. Completion and
chat requests can override the mode, learning rate and target surprise with
`mirostat`, `mirostat_eta` and `mirostat_tau`. Mode 0 selects the regular
sampling chain.

`--usage`, `--help` and `-h` print help to stdout and exit.
`--repeat-last-n` defaults to 64. Zero disables repetition, frequency and
presence penalties. A chat or completion request can set `repeat_last_n`
to override the window, including re-enabling penalties. Negative windows
are rejected as in b13417. For the entire history, use the context size. Use `--repeat-penalty 1`.
`--dry-penalty-last-n` also defaults to 64. Zero turns DRY off, and -1 scans the
whole context.
`TestLlamaServerFlagsClassified` checks the table against the saved
`llama-server --help` output in `testdata/`.

## Waiting requests

When requests outnumber Metal slots, the scheduler considers the first
16 waiters. It estimates the prefix that it can restore from memory,
including recurrent checkpoints and the request's adapter mix. It ages
a request by the prompt and output tokens processed since it entered the
queue. A colder or longer prompt can be passed by at most eight later
admissions during one waiting interval. If it still cannot fit, later
arrivals wait while the active batch drains.

Chat and text completions accept an integer `priority` (larger values
first) and an optional nonnegative `expected_output_tokens` tie-breaker.
The estimate is capped at the generation limit. Equal-priority requests
with no cached matches remain FIFO unless the head cannot fit. A lone waiter has no collection delay. Queue priority only affects
admission.

## Server logs

By default gollama writes plain diagnostics to stderr. Use
`--log-file server.log` to append a second copy, preserving previous
runs. New files are private to the current user. The router writes
child diagnostics through the same logger, with the model name attached.

```sh
gollama -m model.gguf --log-jsonl --log-file server.jsonl
```

`--log-jsonl` writes one JSON object per line to stdout. Fields are
`type` (always `log`), `time` (elapsed microseconds), `level` and `msg`.
With `--calibrate only`, logs go to stderr to keep the result on stdout
parseable. `--log-prefix` and `--log-timestamps` add severity and elapsed
time to plain output. Each of these switches accepts its `--no-` form.

`--verbosity` (`-lv`, `--log-verbosity`) selects errors at 1, warnings
and errors at 2, and all current messages at 3 or higher. Zero is silent.
`--verbose` (`-v`, `--log-verbose`) removes the threshold. `--log-disable`
suppresses server diagnostics and leaves the log file untouched. Command
output such as help and version, flag parsing errors and log file open
errors remain separate. Native library diagnostics can still reach stderr.

The environment equivalents are `LLAMA_ARG_LOG_FILE`, `LLAMA_ARG_LOG_JSONL`,
`LLAMA_ARG_LOG_PREFIX`, `LLAMA_ARG_LOG_TIMESTAMPS` and
`LLAMA_ARG_LOG_VERBOSITY`. Command-line settings take precedence.

## Speech input

For Qwen3-ASR, place the [matching model and audio projector](../../audio/README.md)
in the same directory. With one local `mmproj-<general.name>-*.gguf`
sibling the server discovers the projector automatically. Use `--mmproj`
to choose among multiple files, or `--no-mmproj` to disable media.
Repository models use the same sibling resolution as vision projectors.
The CPU path supports Qwen3-ASR with `-ngl 0`. Use `--no-mmproj-offload`
to run just the projector on CPU while keeping the decoder on Metal.

```sh
go run ./cmd/gollama -m Qwen3-ASR-0.6B-Q8_0.gguf --alias asr
```

Send one base64 WAV in a user message. The request body limit is 32 MiB.
The server downmixes and resamples to 16 kHz. MP3, multiple clips, mixed
image/audio messages and audio log probabilities are unsupported.

```python
import base64
import json
import urllib.request
from pathlib import Path

wav = base64.b64encode(Path("jfk.wav").read_bytes()).decode("ascii")
part = {"type": "input_audio", "input_audio": {"format": "wav", "data": wav}}
body = {"model": "asr", "messages": [{"role": "user", "content": [part]}],
        "temperature": 0, "max_tokens": 80}
request = urllib.request.Request("http://127.0.0.1:9931/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(request) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
```

`GET /props` reports `modalities.audio`. Both streamed and collected
responses omit the generated language header through `<asr_text>` by
default. Usage counts include the header and the projected audio rows.
Use `--special` for raw control text.

## Images

With `--mmproj FILE` (`-mm`, `LLAMA_ARG_MMPROJ`), a Qwen3.5 or Gemma 3 model
answers about images, as in llama-server. The file is the model's vision
projector: `qwen3vl_merger`, for example `Qwen3.5-2B-mmproj-F16.gguf` next to
`Qwen3.5-2B-Q4_K_M.gguf`, or `gemma3`, for example `mmproj-model-f16.gguf`
next to `gemma-3-4b-it-Q4_K_M.gguf`. A chat message can then carry one image as an OpenAI
`image_url` part with a base64 `data:` URL (PNG, JPEG or GIF):

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
  {"type": "text", "text": "What is in this picture?"}]}]}
```

`GET /props` then reports `modalities.vision: true`, and `prompt_tokens`
counts the image's tiles. Gemma 3 scales every image into an 896-pixel
square, centered on black, and always uses 256 image tokens, which attend
to each other in both directions, as in llama.cpp. The projector runs on Metal. `--no-mmproj-offload`
runs it on the CPU. gollama checks at startup that the projector fits the
model.

gollama keeps the projected rows of recent images, up to 64 MiB, so a chat
that sends the same image again skips the projector. The key is a hash of the
image's size and RGB pixels. The startup plan reserves the 64 MiB.

Qwen3.5 image requests run in the same batch as text requests and use the
same KV pool, including `--kv-type q8`. Only the projector itself handles one
image at a time. The prompt cache covers images: a follow-up reuses the
prefix through the image if the preceding text, the projected image and its
tile grid match. Qwen3-ASR recordings work the same way.

Gemma 3 images, and Qwen3.5 images with `--no-kv-unified`, use a separate
decoder that answers one request at a time from its own F16 KV cache, even
with `--kv-type q8`. It keeps the prefix through the last image. Automatic
sizing reserves this decoder, with the context length of the text engine,
before it sizes the text pool. The startup plan and `/props` report the
reservation. Explicit context lengths that cannot fit both engines fail at
startup.

`--mmproj-url URL` (`-mmu`) downloads the projector into the model cache
first. With a Qwen3.5 or Gemma 3 model from `--hf-repo`, automatic selection uses
the same repository revision as the model. It looks for an `mmproj`
GGUF in the model's directory or its nearest matching ancestor, then
prefers the requested quantization tag or the closest bit width.
Use `--offline` to reuse the cached snapshot. If no matching projector
is available, automatic mode serves text only. Use `--no-mmproj-auto`
to skip automatic selection or `--no-mmproj` to disable vision.

With `--media-path DIR`, an image can also be a `file://` URL with a path
relative to that directory, such as `file://scans/page1.png`, as in
llama-server. Absolute paths, `..` and links that leave the directory are
refused; files are limited to the 32 MiB request size.

An `http://` or `https://` image URL is downloaded as in llama-server: at
most 10 MiB, ten seconds and five redirects, and only from public
addresses. Every connection is checked after the name is resolved, so
loopback, private, link-local (cloud metadata) and other internal
addresses are refused. `--media-allow-private-urls`
(`LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS`) allows them.

Media requests do not use speculative decoding or `--context-shift`.
Chat requests can carry up to 32 MiB of JSON. Images
are limited to 50 million pixels. One image per request is supported,
only in user messages. Image log probabilities and video are unsupported.

## Context shift

With `--context-shift` (`LLAMA_ARG_CONTEXT_SHIFT`), a request that fills its
slot's context keeps generating, as in llama-server. The first `--keep` prompt
tokens (`-1` for the whole prompt, BOS kept on top) stay, half of the rest is
dropped, and generation goes on. Requests can set `n_keep` and `n_discard`.
`max_tokens` may then exceed the room the prompt leaves, and `-n -1`
generates until a stop.

On Metal, attention-only models reuse the unchanged prefix and recompute
the tokens that moved after the gap. A shared or published partial page
is replayed from its start. Qwen3.5 can restore a request-private
checkpoint at the last full page in the kept prefix. If the checkpoint
is unavailable, the scheduler rebuilds the shortened history.
The moved tokens now attend only to the retained
history, so replies can differ from llama-server after a shift.
CPU-only serving refuses `--context-shift`.

## Split models

A split model loads from its first shard (`name-00001-of-NNNNN.gguf`) with the
other shards beside it. As in llama-server, `--shard FILE,...` (alias `--ple`,
`LLAMA_ARG_SHARD`) names shards that live elsewhere: a file named like one of
the numbered shards replaces it, and any other GGUF adds its tensors. A GGUF
holding only the per-layer embedding table replaces the model's, and its
numbered shard may then be missing.

## LoRA adapters

Use `--lora-modules legal=legal.gguf --lora-modules code=code.gguf` to serve
two named adapters on one base model. Both start at scale zero for base
requests. Sending `"model": "legal"` to either completions endpoint selects
only the legal adapter at scale 1, even after a server-wide scale change.
Use a unique name per adapter. Both `GET /v1/models` and `GET /lora-adapters`
show these names. To supply an explicit `lora` list, select the base model
or one of its aliases.

`--lora FILE` loads a llama.cpp LoRA GGUF at scale 1, `--lora-scaled
FILE:SCALE` at another scale; both take comma-separated lists and may repeat.
`--lora-init-without-apply` loads them at scale 0. As in llama-server, a
request's `"lora": [{"id": 0, "scale": 0.5}]` sets the adapters it lists and
zeroes the others for that request only, `GET /lora-adapters` lists the
adapters with their server-wide scales, and `POST /lora-adapters` with the same
list replaces those scales. Requests with different adapters or scales share
one Metal batch, and the prompt cache is kept apart per adapter mix. Adapters
need Metal generation with a dense Llama-style model (llama, qwen2, qwen3 and
similar); MoE, Qwen3.5 and CPU-only serving refuse them at startup.

Startup reserves adapter weights and per-row scratch before choosing the
KV pool, including for adapters loaded at scale zero. Calibration uses
the configured scales and distinguishes adapter ranks and targets in
its cache. The weight estimate in `/props` includes the adapter stacks.

For repeated queries on a long dense Qwen3 prefix, the optional
[Hybrid CLS-v2 exporter](../../docs/perf-notes-hybrid-cls.md) pairs a
named adapter with a shorter token prefix. Compression is lossy and
adds an offline preparation step. Keep the original context available.

## Control vectors

`--control-vector FILE` steers generation with a llama.cpp control vector, such
as one made by `llama-cvector-generator`: after each layer N the vector's
`direction.N` is added to every token's residual stream. Pass several files
(comma-separated or repeated) to add them up, `--control-vector-scaled
FILE:SCALE` to scale one, and `--control-vector-layer-range START END` to steer
only layers START through END (by default 1 through the last layer), as in
llama-server. Control vectors apply to every request and require batched
Metal generation with F16 KV. Only active layers consume device memory.

## Model sources

Use `--model` for a local GGUF. For a split checkpoint, pass its first
`-00001-of-*.gguf` file and keep the remaining shards in the same directory.

`--model` also accepts the folder of an MLX 4-bit checkpoint, such as
mlx-community/Qwen3.5-9B-4bit: `config.json`, the safetensors files,
`tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. gollama
reads it as the GGUF file llama.cpp's converter would write, but keeps the
weights in MLX's format, which reads about 12% fewer bytes per token than
Q4_K_M. Dense and routed Qwen3.5 checkpoints are supported, such as
mlx-community/Qwen3.6-35B-A3B-4bit.

`-hf` downloads such a folder from a repository that holds no GGUF files,
for example `gollama -hf mlx-community/Qwen3.5-9B-4bit`. It fetches
`config.json`, the safetensors weights and the top-level `.json`, `.jinja`
and `.txt` files, verifies the weights by their SHA-256 and the small files
by their Git blob id, and skips the search for a GGUF projector. A
`:quant` tag still asks for a GGUF file.

```sh
gollama -hf CompendiumLabs/bge-small-en-v1.5-gguf:F16 --embedding
```

Hugging Face downloads resolve to a commit and verify each GGUF's published
SHA-256 before caching. Choose a specific repository file with `--hf-file`
or supply a direct download URL with `--model-url`. `--docker-repo`
(`-dr`, `LLAMA_ARG_DOCKER_REPO`) pulls a Docker Hub model image as
llama-server does, written `[namespace/]model[:tag]` with namespace `ai/`
and tag `latest` by default (for example `-dr smollm2:135M-Q4_0`); its GGUF
layer is verified against the manifest digest. Add `--offline` to use
the files already cached. Downloads default to the `gollama` directory
under the OS user cache. Set `LLAMA_CACHE` to reuse an existing directory
or `HF_TOKEN` to access a gated Hugging Face repository.
`--cache-list` (or `-cl`) prints the cached Hugging Face models as
`owner/repository:TAG`, the form `--hf-repo` accepts, in llama-server's format.

llama-server's presets work the same way: `--fim-qwen-1.5b-default`,
`-3b-`, `-7b-` and `--fim-qwen-30b-default` (Qwen Coder for `/infill` on port
8012), `--gpt-oss-20b-default` and `--gpt-oss-120b-default` (port 8013) and
`--spec-default`. Each
expands to the options it stands for, downloading the checkpoint if needed,
and options after it override them. `--fim-qwen-7b-spec` and
`--fim-qwen-14b-spec` add the Qwen2.5-Coder 0.5B draft
(`--spec-draft-hf`); as in llama-server it drafts only with
`--spec-type draft-simple`. `--embd-gemma-default` serves EmbeddingGemma
300M embeddings on port 8011. `--vision-gemma-4b-default` and
`--vision-gemma-12b-default` serve Gemma 3 QAT with its projector on port
8014.

`gollama --completion-bash` prints a bash completion script for the options
gollama accepts, spelled as llama-server spells them. Load it with
`source <(gollama --completion-bash)`.

## Several models

Started without a model, gollama becomes a router, as llama-server
does. It serves every model in the Hugging Face cache
(`--cache-list`), in `--models-dir DIR` and in `--models-preset FILE`.
Each model runs in its own gollama child process. The router starts a
child on the first request that names the model and forwards requests to
it.

```sh
gollama --models-dir ./models --models-max 2 -c 8192
```

`--models-dir` follows llama-server's layout. Each GGUF at the top level
is a model named after its file. Each subdirectory is a model named after
the directory: its first shard or single GGUF, with a file whose name
contains `mmproj` as its `--mmproj`. Projector files and draft sidecars
(`mtp-`, `dspark-`, `dflash-`) are not models of their own. Links are
followed. A directory model replaces a cached model of the same name.

`--models-preset` reads llama-server's INI presets. A `[*]` section
applies to every model. A section named after a model configures it, and
any other section defines a model with `model` or `hf-repo`. Keys are
option names without dashes, their short forms or their environment
variables (`c = 8192`, `n-gpu-layers = all`,
`LLAMA_ARG_N_PREDICT = 64`). Boolean options take `true`, `false`, `on`
or `off`. `load-on-startup = true` loads a model at startup.
`stop-timeout` sets the seconds to wait after an unload before the child
is killed (default 10). The router checks every model's options at
startup.

The router's own options apply to every child and win over presets,
which win over the `[*]` section. The router keeps its address, API keys,
TLS, CORS and `--api-prefix` to itself. A child listens on loopback with
a random key only the router knows.

POST requests are routed by the `model` field of their JSON body, other
requests by the `model` query parameter (`GET /props?model=NAME`).
`GET /models` and `GET /v1/models` list every model with its status
(`unloaded`, `loading`, `loaded` or `unloading`), its child's arguments,
and `failed` with the `exit_code` when a child exited on its own.
`POST /models/load` and `POST /models/unload` with `{"model": NAME}`
start and stop a child.

A request for an unloaded model loads it first. `--no-models-autoload`
(`LLAMA_ARG_MODELS_AUTOLOAD`) answers such requests with an error, and
`?autoload=true` or `false` overrides that per request. `--models-max N`
(default 4, 0 for no limit) bounds the loaded models. Loading another
unloads the least recently used model that has no request running. When
every loaded model is busy, the request fails with "model limit reached,
try again later". `--models-memory-margin MiB` also unloads idle models
until the new model's files plus the margin fit the free memory. If
nothing idle is left, the router loads the model anyway, as llama-server
does. Each child sizes its context from the memory free when it starts,
so set `-c` to share memory between models.

The model download (`POST /models`, `DELETE /models`), `/models/sse`
events and `?reload=1` are not served yet.

## Embeddings

Start the server with `--embedding --model path.gguf` for a BERT, Qwen3 or
EmbeddingGemma (`gemma-embedding`) checkpoint. Send a string, a list of strings, or token IDs to
`POST /v1/embeddings`.

```sh
go run ./cmd/gollama --embedding --model models/bge-small-en-v1.5-f16.gguf
curl http://127.0.0.1:9931/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"input":["Index this passage.","Find a related passage."],"encoding_format":"float"}'
```

The server uses the GGUF pooling mode and defaults to L2 normalization.
Use `--pooling` or `--embd-normalize` to select another mode.
Use `"encoding_format":"base64"` for
base64-encoded little-endian float32 vectors.

`POST /embeddings` and `/embedding` reply in llama-server's own format, an
array of `{"index": 0, "embedding": [[...]]}`. All three endpoints accept
`content` in place of `input`, which always selects that format.

On Metal, causal Qwen3 last-token embeddings and rerank scores share a
prefix across groups and requests. A reusable boundary has the same token
IDs and length as an independently prefilled prefix of at least 32 tokens.
Waiting clients can share one submission up to the configured slot and
token limits. Each private suffix keeps its original matrix and attention
shapes. An exact repeat of the last sequence can reuse its final row.

EmbeddingGemma attends in both directions, with the sliding-window layers
limited to 256 tokens on either side, as in llama.cpp. The Metal encoder
keeps temporary activations on the GPU and processes each sequence
independently. Use `-ngl 0` for CPU inference. GGUFs converted with sentence-transformers
dense layers (`dense_2`, `dense_3`) are refused.

For batched Metal requests with prompt reuse enabled,
`--slot-prompt-similarity` (`-sps`) sets the minimum common prefix as a
fraction of the incoming prompt. The longest match must strictly exceed
the threshold (default 0.10). Otherwise the scheduler picks the least
recently used idle slot. Set zero to always use that selection order.
This still allows reuse in the chosen slot and through shared KV pages.
The accepted range is 0 to 1. Only matching adapter configurations
can reuse a prefix. When the longest matching recurrent history
has advanced beyond the shared tokens, GoAI can resume from an
earlier parked checkpoint that also exceeds the threshold. A matching
private checkpoint of equal or greater length takes priority.

Use `--cache-ram N` (`-cram`, `LLAMA_ARG_CACHE_RAM`) to limit idle
Metal prompt data in MiB. The default is 8192. Set −1 to use only
the existing KV pool and recurrent checkpoint budgets.

`--cache-ram 0` keeps only the token IDs and KV still held by each
slot. It disables extra prompt snapshots and cannot be combined with
`--cache-disk`. With unified KV, the decoder releases pages when the
last slot drops them. It reclaims idle slots before growing the pool.
Active requests can still share a common prefix. A recurrent model
can extend its live state but cannot rewind it without a checkpoint.
To evaluate prompts from scratch by default, also set
`--no-cache-prompt`.

With a positive limit and unified KV, the next request can choose a
matching slot before the server applies the budget to other idle
slots. This is the default `--cache-idle-slots` policy. With
`--no-cache-idle-slots` (or `LLAMA_ARG_CACHE_IDLE_SLOTS=0`), pages
held by idle slots stay available until the pool needs them. Both
policies charge detached pages and extra recurrent snapshots against
the budget. Shared pages count once. When a single page exceeds the
budget and disk caching is off, the decoder skips the page index
and reuses the selected slot directly.

Fixed slots retain their existing KV and token IDs, just as at zero. The
scheduler skips fixed-slot snapshots that cannot fit even in an empty
cache. If only one fits, it reserves that space for the final prompt
state. Prompt chunk sizes stay the same. When slots compete for space,
the scheduler evicts older snapshots from the least recently used
idle slot first. Active requests and context-shift state stay available.
Eviction returns pages to the KV pool and releases saved snapshots.
The pool retains its allocated slabs, so this setting does not cap
total device memory.

With `--cache-disk DIR` (`-cdisk`, `LLAMA_ARG_CACHE_DISK`), prompt KV
pages that the Metal pool evicts are written to files in `DIR`. A later
prompt with the same prefix loads them back instead of evaluating them
again, also after a restart. A clean shutdown also writes the pages still in
the pool. Files live in a private subdirectory keyed by the model, effective
architecture settings, attention layout, control vector and ordered
LoRA factors. Each mix of adapter scales has its own hash chain. Enabling
persistence adds a one-time scan of all tensor bytes per launch. The
reader checks page identity, length and CRC32C before reuse. Treat the
directory as sensitive prompt data and use a separate location per
server. The files are unencrypted.

`--cache-disk-max-size N` limits stored pages per model subdirectory to
N MiB (default -1, unlimited). The oldest entries are discarded first.
`--cache-disk-min-tokens N` sets the minimum complete-page prefix to
store and the minimum number of additional tokens to restore (default
1024).

The cache needs the paged Metal KV pool, so it cannot be combined with
MTP drafts. Files stay valid when the automatic context changes between
launches, except for models with latent attention (DeepSeek-V2), where
the context also selects how a prompt is evaluated.

Qwen3.5 models also need their recurrent state at the token where a
prefix ends. The cache stores that state for known branches and for the
last two checkpoints before a prompt's end, and restores a prefix only up
to such a state. Other periodic checkpoints stay in memory. A state takes
50.25 MiB for Qwen3.5-9B. By default, prompts below 512 tokens have no
checkpoint on a full page and are not restored. With Qwen3.5-9B Q4_K_M on an M2 Pro
(19-core GPU, 32 GiB), a prompt of 8,364 tokens gave these times to the
first text, with other programs using the GPU:

| Launch | Reused tokens | First text |
|---|---:|---:|
| Empty cache | 0 | 32.10 s |
| Restart, same prompt | 8,352 | 0.24 s |
| Restart, other last question | 8,192 | 1.03 s |

The files took 379 MB. Reading them paused another running stream once
for 0.19 s. Replies matched those without a disk cache.

On the same machine, a 1,025-token Qwen3-8B Q4_K_M prompt reused 1,024
tokens on two restarts.
First text took 78–84 ms after readiness and 834–860 ms from launch.
With persistence disabled it took 2.98 s and 3.21 s respectively.
The first launch with an empty disk cache took 4.09 s from launch.
All four runs returned identical text.

Use `--cache-prompt` or `--no-cache-prompt` to set the default for
prefix reuse. `LLAMA_ARG_CACHE_PROMPT` also sets the default. A request
can override it with `"cache_prompt": false` or `true`. Cold requests
evaluate their own prompt and do not publish reusable prefixes.

For recurrent Qwen models on Metal, `--checkpoint-min-step N` (or
`-cms N`, environment `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT`) sets
the spacing of periodic prompt snapshots. GoAI keeps its 512-token
default. Positive values round up to a multiple of 32 tokens. Zero
allows a snapshot on every full page. Terminal pages, shared branches
and context shifts can still need separate snapshots. Short intervals
can reduce replay when requests share a prefix, but cost extra prefill
passes. If the 256 MiB budget cannot hold all scheduled snapshots,
GoAI samples the periodic positions across the eligible range and
prioritizes the end of the prompt. This can improve reuse for earlier
branches at the cost of replaying more rows for some late branches.

With paged KV, a chat request marks where its system prompt and tool
declarations end. GoAI keeps the last periodic snapshot in that part
while such snapshots take at most half of the budget. A new conversation
with the same system prompt can resume there after a long one filled the
budget. For a shorter system prompt, a lone request can save its first
full prefill chunk if the chunk covers at least 256 tokens, ends on a
32-token page inside the shared text and leaves more prompt rows to
process. This needs room for at least two checkpoints. It can cost an
extra expert pass on the first request. With 256-row solo chunks and the
default spacing, a new chat sharing 268 system tokens can reuse 256.
Dense Qwen3.5 models with paged Metal KV and eligible resident MLX4
expert models on M2 Pro can save a snapshot inside a wide prefill pass. A 512-row pass crossing a 454-token
shared header can retain 448 tokens without splitting the projections.
With two 256-row chunks sharing expert reads, GoAI can retain 416
of those tokens. It leaves one extra page to keep short follow-ups
on the grouped FP32 projection path. When an idle slot is available,
GoAI also keeps the 256-token state there for related headers. This
uses existing recurrent storage and leaves the slot available for new
requests. The slot may previously have held an older continuation of
up to 512 tokens. The newest continuation and private checkpoints
are protected. Reuse depends on both the state and KV pages surviving.
Restoring a shorter suffix can introduce floating-point differences.
For a Go scheduler, set `gpu.BatchRequest.SharedPrefix`.

With paged KV, GoAI can also save a checkpoint where a running
prompt diverges from the next queued prompt, even while other slots
are generating tokens. Among eligible prompts it chooses the longest
shared prefix. When the first waiting request is admitted or cancelled,
GoAI checks the new queue head and drops any obsolete split.
Both requests must allow prompt caching and use
matching adapters.
GoAI saves a new branch at least one page ahead or retains a branch
already reached at the current position. Later periodic snapshots
leave room for the branch and final prompt state. This requires at
least two checkpoints and can displace an older private prompt.
A partial page can reuse idle storage outside the matched prefix
when no free page remains. Admission order stays the same.

When the Metal scheduler is idle, an exact repeat can reuse the
last single-row logits if the entire consumed history and adapter
settings match. The new request applies its own sampler, biases and
log probability settings. A hit includes the final input token in
`cached_tokens`. An intervening model pass invalidates the borrowed
row. Generating multiple tokens usually advances the live history
beyond the original prompt, so repeating it will need a replay.

With paged KV, an idle slot can retain a skipped page boundary in its
existing recurrent state. When a snapshot buffer is reassigned,
GoAI can preserve the last full page before that token in an empty
slot or replace an older parked state. The saved state remains useful
only while the corresponding KV pages are available.

The paged Metal decoder can move an evicted shared header into idle
recurrent storage from 256 tokens on dense Qwen3.5 and from 288 tokens
on eligible MLX4 expert models on M2 Pro.
The decoder prefers a header with no other snapshot over an ordinary
idle history. For headers of 512 tokens or more, an older history
up to 512 tokens longer than the checkpoint can yield its slot and
need more replay. For shorter headers this limit stays at 512 tokens.
The slot stays available for active requests.
Setting `--slot-prompt-similarity 0` keeps recency-based selection
and disables this transfer.

If no spare state is available, the decoder can keep the most recently
completed prompt by recycling a periodic checkpoint. It first considers
idle checkpoints, then the most recent periodic stop in a running prefill.
A checkpoint that has already served a branch is excluded from this
choice. A later branch at the displaced position can require more replay.

For a prompt ending inside a page, a spare slot can keep the state
before the last token while the original slot keeps its continuation.
This shares complete pages and copies the writable tail into one free
page. If no spare slot or page is available, the decoder cannot make
this second copy.

An older continuation without a private
snapshot can yield its slot if it shares all but at most two trailing
pages with the newest idle continuation. Returning to that older branch
may require replay. Any new request can take the slot. The extra match
also disappears if its KV pages are evicted or the idle cache budget
is too small.

Use `--ctx-checkpoints N` (`-ctxcp`, `--swa-checkpoints`, or
`LLAMA_ARG_CTX_CHECKPOINTS`) to bound saved recurrent prompt states
per slot. The default is 32. The shared 256 MiB budget can evict them
sooner. A shared checkpoint counts once against the slot that saved it.
The single-sequence decoder keeps at most one. Set zero to skip prompt
snapshots, for example when serving unrelated prompts under memory
pressure. Live forks and state needed for context shifts still work.
For a Go scheduler, `BatchSchedulerConfig.MaxCheckpoints` uses zero
for the decoder's shared budget alone and −1 to disable snapshots.

On M2 Pro, automatic context and KV planning can reserve 256 MiB
and borrow unused KV memory for additional dense Qwen3.5 snapshots.
This applies to 9B MLX4 and IQ4_XS and to the tested
[0.8B, 4B and 9B Q4_K_M layouts](../../docs/perf-notes-calibration.md#qwen35-q4_k_m-prompt-reuse)
and [2B Q4_K_M](../../docs/perf-notes-calibration.md#qwen35-2b-at-the-16-stream-boundary).
At 16 slots, one snapshot per stream needs 308.25 MiB for 0.8B and 2B
and 804 MiB for 4B and 9B. If the memory and cache limits permit,
the server can also save a [page near the prompt end](../../docs/perf-notes-calibration.md#keeping-a-branch-point-and-a-final-prompt)
for later edits. At 16 slots that uses up to 616.5 or 1608 MiB.
When three snapshots per stream fit the 2 GiB ceiling, the cache
and the checkpoint limit, the plan can also keep an existing stop
[near the midpoint](../../docs/perf-notes-calibration.md#recovering-midpoint-edits).
At 16 slots this increases the 0.8B and 2B limits to 924.75 MiB. The 4B
and 9B plans remain at two snapshots per stream at this width.

The server prints its selected allowance at startup. A growing
context can evict earlier snapshots. An explicit context
or pool size disables this borrowing. See the
[concurrency measurements](../../docs/perf-notes-omlx.md#dense-replay-capacity-at-full-occupancy).

Use `--ignore-eos` to mask the model's end-of-generation tokens for
fixed-length runs. A request can override it with `"ignore_eos": false`
or `true`. Stop strings and the output token limit still apply.
Structured output requires EOS to end its grammar.

## Reranking

`--rerank` (or `--reranking`, `LLAMA_ARG_RERANKING`) serves llama-server's
`/rerank`, `/reranking`, `/v1/rerank` and `/v1/reranking` with a reranking
GGUF such as Qwen3-Reranker: it implies `--embedding --pooling rank`. Each
document is scored with the model's `tokenizer.chat_template.rerank` prompt
and its `cls.output` classifier. Requests with `documents` get Jina's reply
(`results` with `relevance_score`, `usage`), and requests with `texts` get
TEI's (a bare array with `score`, and `text` when `return_text` is set);
`top_n` keeps the best documents. Unlike llama-server, gollama refuses a
query or document that contains control tokens instead of parsing them into
the prompt. The total limit is 1,048,576 prompt tokens per request,
including the repeated query and template for each document. Split
larger document lists across requests.

```bash
gollama -m qwen3-reranker-0.6b-q8_0.gguf --rerank
```
