# Direct float32 cache writes during Metal prefill

On a 32 GiB Apple M2 Pro, GoAI processed a 128-token SmolLM2-135M-Instruct
prompt in 9.237 ms, down from 14.775 ms. MLX took
13.216 ms and PyTorch's dynamic-cache path took 21.880 ms.
GoAI led 10 of the ten workload medians and won 80 of 80 paired
comparisons against the fastest incumbent in each campaign.

| Workload | Previous GoAI | GoAI | PyTorch dynamic | PyTorch static | MLX | GoAI wins |
|---|---:|---:|---:|---:|---:|---:|
| pp1 | 4.953 | 4.552 | 10.846 | 11.166 | 5.615 | 8/8 |
| pp8 | 5.561 | 4.950 | 14.173 | 14.483 | 8.105 | 8/8 |
| pp17 | 6.692 | 5.656 | 17.579 | 17.899 | 8.544 | 8/8 |
| pp32 | 7.295 | 5.522 | 17.785 | 18.015 | 8.782 | 8/8 |
| pp64 | 9.585 | 6.568 | 18.688 | 18.957 | 10.607 | 8/8 |
| pp128 | 14.775 | 9.237 | 21.880 | 22.321 | 13.216 | 8/8 |
| tg32 | 146.231 | 145.744 | 353.111 | 358.768 | 179.606 | 8/8 |
| pp17_ctx32 | 8.427 | 7.041 | 18.677 | 18.791 | 8.724 | 8/8 |
| pp32_ctx64 | 9.163 | 8.376 | 18.829 | 18.998 | 8.814 | 8/8 |
| pp64_ctx128 | 10.718 | 8.905 | 20.187 | 20.203 | 10.615 | 8/8 |

Times are ms per forward, including all 32 synchronized steps for `tg32`.
`pp64_ctx128` appends 64 queries after a 128-token prefix. Every engine
populated that prefix before timing. `tg32` serves as a generation control.

## Method and coverage

Eight fresh-process campaigns rotated the order of GoAI, the prior
revision, PyTorch 2.15.0 MPS with both Transformers 5.25.1 SDPA caches,
and MLX 0.32.5 with MLX LM 0.32.2. The table gives medians of the eight
process medians. Each process warmed each workload for at least 75 ms and
two forwards, then recorded seven observations. All engines read the same
weights and token IDs, used float32 weights, activations and KV storage,
and computed only the last row of the vocabulary projection. Timing
excluded model loading, tokenization, prefix construction, sampling and
downloading logits. The machine ran macOS 27.0.1 and Go 1.27.4 with SIMD
and cgo. The prior revision was `0746ff70`.
[All 2,800 timed forwards](samples.csv).

The decoder rotates queries and keys while splitting the packed projection
into contiguous query rows and final cache destinations. The cache
element offset is independent of the rotary position. In the previous
dense float32 prefill path, each of the three band copies recorded a blit
per prompt row per layer. At 128 tokens across 30 layers this meant
11,520 per-row copy commands. New cache writes also handle nonzero
prefixes. Tests compare all keys and values, verify untouched regions
on both sides of an append, and check the recorded encoder labels.

Three English token streams and nine prefill or append shapes compared
1,327,104 logits and 432 greedy continuation tokens between GoAI
revisions. Every logit and token matched bit for bit. Each engine also
reproduced its own outputs across all eight campaigns. The quality file
includes differences from the previous GoAI build for each Python
implementation. [Full hashes, differences and tokens](quality.csv).

## Reproduction

Use the [checkpoint and software versions from the dense matrix campaign](../m2-dense-matmul-20261203/README.md).
The committed prompt file contains the exact IDs used by every engine.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
export GOAI_DENSE_MODEL=/path/to/SmolLM2-135M-Instruct
GOAI_DENSE_MODEL_OUT=/tmp/goai-model GOAI_DENSE_CACHE_APPENDS=1 \
  go test -count=1 -run '^TestDenseLlamaCheckpoint$' ./llamagpu
for engine in mlx torch-static torch-dynamic; do
  python testdata/bench_smollm2_dense.py --engine "$engine" --model "$GOAI_DENSE_MODEL" \
    --output "/tmp/$engine-model" --cached-appends
done
```

Copy `llamagpu/dense_llama_benchmark_test.go` to the earlier checkout
to include the three cached-append workloads there.
