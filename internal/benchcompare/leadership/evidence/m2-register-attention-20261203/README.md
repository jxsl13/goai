# Matrix-unit attention on Apple M2 Pro

With 256 float32 queries and 1,536 cached tokens, GoAI’s explicit FlashMM
operation took 1.094 ms, down from 1.882 ms.
The fastest of four MLX 0.32.5 configurations took 1.220 ms. FlashMM
finished ahead of all four in 8 of eight rounds. In the corresponding
TinyLlama model workload, GoAI processed 1,587.1 appended tokens/s and
llama.cpp processed 1,751.0. The model uses quantized weights, f16 KV and
the default cached attention operation.

The host was an Apple M2 Pro with 32 GiB of unified memory running macOS
27.0.1. Both Go binaries used Go 1.27.4 with SIMD and cgo enabled. The
previous revision was `069808b7`. The external configurations used Python
3.14.7, NumPy 2.5.5 and MLX/MLX Metal 0.32.5.

## Attention latency

Times are milliseconds per synchronized forward. The fixture has 32 query
heads, four KV heads and 64 float32 features per head. The default column
uses the recorder’s regular MHA dispatch. FlashMM selects matrix-unit
attention explicitly. The MLX column gives the lowest median across the
two input layouts, each tried with automatic and explicit fused dispatch.

| Queries | Cached tokens | Previous default | Updated default | Previous FlashMM | Updated FlashMM | Fastest MLX | FlashMM wins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 512 | 0.171 | 0.171 | 0.317 | 0.319 | 0.169 | 0/8 |
| 32 | 0 | 0.162 | 0.159 | 0.163 | 0.159 | 0.164 | 2/8 |
| 32 | 128 | 0.242 | 0.219 | 0.195 | 0.179 | 0.175 | 0/8 |
| 32 | 512 | 0.358 | 0.296 | 0.288 | 0.237 | 0.215 | 0/8 |
| 32 | 1536 | 0.665 | 0.511 | 0.570 | 0.329 | 0.317 | 1/8 |
| 64 | 512 | 0.559 | 0.441 | 0.330 | 0.268 | 0.274 | 4/8 |
| 128 | 0 | 0.252 | 0.226 | 0.252 | 0.224 | 0.196 | 0/8 |
| 128 | 1024 | 1.523 | 1.115 | 0.750 | 0.508 | 0.553 | 6/8 |
| 256 | 1536 | 3.350 | 2.977 | 1.882 | 1.094 | 1.220 | 8/8 |

Eight rounds rotated all eight configurations through every execution
position. Each ran in a fresh process, with at least 200 ms and three
forwards of warmup per shape. Each round median covers nine means of eight
individually synchronized forwards. The table gives the median of those
eight round medians. Inputs were resident on the same GPU. Each output
element passed the independent float64 NumPy reference check. The largest
absolute difference from that reference was 1.61e-07.
[All 5,184 operator observations](attention.csv).

## Additional head layouts

Two further six-round comparisons used eight independent query/KV heads and
16 query heads sharing a single KV head. Both used all nine shapes and the
same float64 oracle. The table gives synchronized latency in milliseconds.
FlashMM won all six rounds at the largest shape for each layout. MLX led
all six at 32 queries over 512 cached tokens for each layout.
[All 5,832 head-layout observations](head-layouts.csv).

| Query heads | KV heads | Queries | Cached tokens | FlashMM | Fastest MLX | FlashMM wins |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 32 | 512 | 0.235 | 0.205 | 0/6 |
| 8 | 8 | 32 | 1,536 | 0.218 | 0.289 | 5/6 |
| 8 | 8 | 128 | 1,024 | 0.285 | 0.275 | 1/6 |
| 8 | 8 | 256 | 1,536 | 0.461 | 0.509 | 6/6 |
| 16 | 1 | 32 | 512 | 0.242 | 0.209 | 0/6 |
| 16 | 1 | 32 | 1,536 | 0.254 | 0.301 | 5/6 |
| 16 | 1 | 128 | 1,024 | 0.347 | 0.381 | 6/6 |
| 16 | 1 | 256 | 1,536 | 0.683 | 0.749 | 6/6 |

## Trained TinyLlama throughput

Five fresh-process campaigns alternated the previous and updated Go builds.
Each Go timing was bracketed by live runs of llama.cpp v1.1.0, build 12774
(`171527522`), on the same GPU. Both engines used TinyLlama-1.1B Q4_K_M
with f16 KV. The GGUF SHA-256 was
`9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0`.
Each table entry is the median of five campaign medians, in tokens/s.
For cached appends, the engines populated the prefix before timing. Each
engine used its usual synthetic input IDs. Host tokenization, sampling
and downloading logits were outside the timed interval.

| Workload | Previous GoAI | Updated GoAI | llama.cpp | Updated GoAI wins |
|---|---:|---:|---:|---:|
| Prompt 16 | 1,090.9 | 1,101.2 | 1,003.4 | 5/5 |
| Prompt 32 | 1,456.2 | 1,476.1 | 1,437.0 | 5/5 |
| Prompt 64 | 1,787.1 | 1,798.4 | 1,808.7 | 1/5 |
| Prompt 128 | 1,991.5 | 2,010.4 | 1,997.1 | 5/5 |
| Prompt 256 | 2,217.8 | 2,246.9 | 2,136.8 | 5/5 |
| Prompt 512 | 2,239.7 | 2,285.7 | 2,217.7 | 5/5 |
| Prompt 1024 | 2,209.1 | 2,288.4 | 2,148.8 | 5/5 |
| Prompt 2048 | 2,067.2 | 2,195.4 | 2,013.4 | 5/5 |
| Append 32 after 128 cached tokens | 1,368.7 | 1,381.3 | 1,408.8 | 0/5 |
| Append 32 after 512 cached tokens | 1,305.6 | 1,316.6 | 1,341.0 | 0/5 |
| Append 32 after 1536 cached tokens | 1,149.3 | 1,163.6 | 1,176.5 | 0/5 |
| Append 64 after 512 cached tokens | 1,564.7 | 1,570.5 | 1,663.4 | 0/5 |
| Append 128 after 1024 cached tokens | 1,588.2 | 1,591.6 | 1,750.8 | 0/5 |
| Append 256 after 1536 cached tokens | 1,584.4 | 1,587.1 | 1,751.0 | 0/5 |
| Decode 64 after 512 cached tokens | 185.5 | 185.5 | 179.7 | 5/5 |

GoAI led seven of eight empty-context prompt lengths in all five campaigns.
llama.cpp had the higher median at 64 prompt tokens and led every cached
append. The isolated decode control uses its own single-query kernel.
[All 1,800 model timing samples](tinyllama.csv).

## Computation and numerical checks

The GPU stages K transposed and V in row order, reusing one threadgroup
tile. Matrix accumulators and probabilities stay in registers. For a long
cached prefix, explicit FlashMM can split the keys across workgroups and
combine their weighted outputs using the partial softmax maxima and sums.
The command buffer owns this scratch until completion. The process can then
reuse one completed buffer of up to 16 MiB per purpose.

Square default MHA uses natural exponentials, 32-key blocks, and the
previous feature and softmax summation order. A register exchange groups
eight consecutive probabilities on each lane for that reduction. Default
cached MHA uses the decode-order value calculation. A trial using the
explicit operation’s reduction for the default square path exceeded the
0.002 trained-logit NRMSE threshold on four of 42 cases.

The shipping model replay covered two tokenized English prompts, ascending
token IDs, seven append shapes and both f16 and f32 KV. The two revisions
produced identical float32 bits for all 2,688,000 final prompt and following
decode logits, and identical IDs for all 1,344 greedy continuation tokens.
The Metal regressions also cover noncausal attention, partial tiles, output
guards, and overlapping recorder lifetimes.
[All 42 paired fingerprints](trained-fingerprints.csv).

## Reproduction

Use the Python versions above and put the selected `llama-bench` executable
on PATH. Run the commands from the repository root.

```sh
export CGO_ENABLED=1 GOEXPERIMENT=simd GOTOOLCHAIN=go1.27.4
git worktree add --detach /tmp/goai-attn-before 069808b7
(cd /tmp/goai-attn-before && go test -c -o /tmp/attn-before.test ./internal/benchcompare)
go test -c -o /tmp/attn.test ./internal/benchcompare
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python testdata/bench_mlx_attention.py /tmp/attn.test --baseline /tmp/attn-before.test --campaigns 8 --csv /tmp/attention.csv
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python testdata/bench_mlx_attention.py /tmp/attn.test --heads 8 --kv-heads 8 --campaigns 6 --csv /tmp/attention-mha.csv
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python testdata/bench_mlx_attention.py /tmp/attn.test --heads 16 --kv-heads 1 --campaigns 6 --csv /tmp/attention-mqa.csv
export GOAI_TINYLLAMA_GGUF=/path/to/tinyllama-1.1b-q4km.gguf
go test -count=1 -v -run '^TestTinyLlamaVsLlamaCpp$/^(pp[0-9]+(_ctx[0-9]+)?|tg64_ctx512)$' ./llamagpu
cp llamagpu/attention_replay_test.go /tmp/goai-attn-before/llamagpu/
(cd /tmp/goai-attn-before && GOAI_ATTENTION_REPLAY_CSV=/tmp/before.csv go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu)
GOAI_ATTENTION_REPLAY_CSV=/tmp/current.csv go test -count=1 -run '^TestTinyLlamaAttentionReplay$' ./llamagpu
cmp /tmp/before.csv /tmp/current.csv
```
