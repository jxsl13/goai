# ADR-0020: Paged KV for batched Metal serving

Accepted July 13, 2026 (§T560). Revised December 27, 2026
([#2419](https://github.com/jxsl13/goai/issues/2419)).

## Decision

Use a shared, bounded pool of 32-token KV pages when the Metal serving
plan selects paged attention. The original decision deferred paging until
a scheduler could run several sequences against one memory pool.
Continuous batching in gollama met that condition.

The [server](../../cmd/gollama/engine.go) passes the planned pool size to
the batched Metal decoder and submits requests through
`gpu.NewBatchScheduler`. Library callers can select a pool by bytes or
tokens with `gpu.WithMetalKVPoolBytes` or `gpu.WithMetalKVPoolTokens`.
Zero selects contiguous storage. The decoder allocates backing storage as
sequences grow. Admission accounts for shared pages and the private space
needed to continue each request. When capacity is tight, an eligible
request can run while a larger one waits.

## Reuse and isolation

- The [prefix index](../../nlp/gpu/metal_paged_prefix.go) identifies
  complete pages by token IDs and their parent prefix. The decoder and
  adapter state determine the root. Matching requests can attach the same
  physical pages. The pool can reclaim unreferenced cached pages under
  pressure.
- A continuation that writes into a shared partial page needs a private
  tail. On hybrid Qwen models the recurrent and convolution state must
  also match the restored position. A fork can keep the original
  continuation when an empty slot and a free tail page are available.
  [Checkpoint fork measurements](../perf-notes-serving-agent.md#forking-a-partial-prompt-checkpoint)
- Sharing storage saves capacity. Sharing the attention calculation also
  saves reads. On eligible M2 Pro binary16 batches the encoder finds a
  common leading run of pages, evaluates it across the grouped queries,
  then merges those softmax statistics with each private tail. Head width,
  query grouping, visible keys and batch size determine the crossover.
  [Selection rules and serving results](../perf-notes-shared-prefix.md)

## Verification

With Qwen3.5-9B Q4_K_M on a 32 GiB M2 Pro, a two-slot pool configured for
16,384 tokens started with 64 pages. Advancing one sequence to 2,049
reserved rows grew it to 320 pages. Metal reported exactly 256 MiB of
additional allocation. This checks allocation using `AdvanceUncomputed`.
Separate tests compare actual logits with contiguous KV, exercise
eviction and verify that a private fork preserves the live continuation.

```sh
GOAI_TEST_PAGED_QWEN_GGUF="$GGUF" go test ./nlp/gpu -count=1 -v \
  -run '^(TestMetalPagedQwen9BExtentAllocation|TestMetalPagedKVMatchesContiguous|TestMetalPagedQwenMatchesContiguous|TestMetalPagedPrefixSurvivesOnePageEviction|TestPrivatePromptForkKeepsLiveContinuation)$'
```

See the [shared-prefix benchmark](../perf-notes-shared-prefix.md#rechecking-the-page-table-crossover)
for the isolated kernel effect and [serving capacity](../perf-notes-serving.md#paged-metal-kv-capacity)
for pool sizing and cache metrics.
