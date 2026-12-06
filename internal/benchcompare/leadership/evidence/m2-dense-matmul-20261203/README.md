# Float32 matrix multiplication on Apple M2 Pro

Eight counterbalanced campaigns compared the public GoAI Metal API with
PyTorch 2.15.0 MPS and MLX 0.32.5 on a 32 GiB Apple M2 Pro, macOS 27.0.1.
Both GoAI builds used Go 1.27.4, SIMD and cgo. The previous revision was
`f227b9fa`. All 67 shape and timing combinations produced the same
float32 output digest across the four builds and all campaigns.

The updated GoAI had a lower median wall time than both Python libraries
in **63 of 67 comparisons** and improved on the preceding GoAI revision
in 65. At 1024³ the resident queue measured 421.4 µs, equivalent to
5,097 GFLOP/s. The table shows resident queue times in µs per product.
Wins compare GoAI with the faster Python engine in each campaign.

| M × K × N | Previous | GoAI | PyTorch | MLX | GoAI wins |
|---|---:|---:|---:|---:|---:|
| 64 × 64 × 64 | 17.6 | 13.2 | 30.4 | 43.7 | 8/8 |
| 256 × 256 × 256 | 29.6 | 24.2 | 41.1 | 47.3 | 8/8 |
| 512 × 512 × 512 | 78.8 | 75.9 | 95.6 | 91.7 | 8/8 |
| 1024 × 1024 × 1024 | 454.8 | 421.4 | 452.7 | 444.5 | 8/8 |
| 2048 × 2048 × 2048 | 3,311.9 | 3,072.9 | 3,120.8 | 3,103.9 | 8/8 |
| 1 × 2048 × 2048 | 170.8 | 82.5 | 85.4 | 112.7 | 7/8 |
| 8 × 2048 × 2048 | 207.1 | 81.7 | 120.1 | 81.3 | 4/8 |
| 32 × 2048 × 2048 | 231.7 | 90.8 | 127.8 | 123.2 | 8/8 |
| 128 × 2048 × 2048 | 278.2 | 251.9 | 259.9 | 272.7 | 8/8 |
| 16 × 1024 × 4096 | 122.9 | 80.5 | 100.2 | 159.2 | 8/8 |
| 1024 × 256 × 64 | 69.8 | 24.1 | 40.1 | 45.6 | 8/8 |
| 31 × 255 × 257 | 73.6 | 21.7 | 40.1 | 46.7 | 8/8 |
| 13 × 769 × 1057 | 155.4 | 30.9 | 57.4 | 74.9 | 8/8 |
| 127 × 513 × 31 | 119.7 | 18.3 | 42.9 | 46.4 | 8/8 |
| 128 × 576 × 1536 | 76.9 | 65.4 | 84.4 | 76.1 | 8/8 |
| 257 × 255 × 255 | 35.3 | 35.3 | 43.2 | 50.1 | 8/8 |
| 768 × 768 × 768 | 209.3 | 196.8 | 221.1 | 202.4 | 8/8 |
| 1025 × 1023 × 1027 | 1,041.7 | 498.8 | 568.2 | 540.8 | 8/8 |
| 1536 × 1536 × 1536 | 1,494.0 | 1,338.7 | 1,320.1 | 1,364.4 | 0/8 |
| 512 × 1024 × 2048 | 482.4 | 423.4 | 456.3 | 446.4 | 8/8 |
| 1024 × 32 × 1024 | 39.0 | 37.9 | 47.6 | 65.7 | 8/8 |

The matrix list includes square and rectangular problems, widths that end
inside an eight-element tile and a short inner dimension. Each process
used identical deterministic dyadic values. Their products and partial sums
fit in float32 for these shapes, allowing an exact digest comparison.
The model replay below tests ordinary trained weights.

- **Host** begins with CPU arrays and ends with a materialized host result.
  GoAI calls `backend.Execute`. PyTorch transfers operands and copies the
  result back. MLX constructs arrays and materializes a NumPy result.
- **Sync** uploads inputs before timing and synchronizes every product.
  GoAI uses `Recorder.MatMul`. PyTorch uses an existing output buffer.
- **Queue** records or enqueues 16 products, then synchronizes. The largest
  2048³ case uses four products per group.
- **Rotating** uses the queue protocol with eight distinct resident right
  operands for the four designated projections. This exercises a larger
  working set than repeatedly reading one weight.

Each boundary warmed for at least 75 ms and three forwards. The report
takes the median of nine observations per process, then the median of
the eight process medians. Ordering rotates between campaigns and reverses
in the second half. Device allocations for resident inputs and the final
digest download fall outside the timed interval.
[All 67 comparisons and digests](matrix-summary.csv) and [all 19,296 samples](matrix-samples.csv).

The four remaining median leads were MLX on the queued 8×2048 by
2048×2048 product, and PyTorch on synchronized and queued 1536³
products and the synchronized 1024×32 by 32×1024 product. For the last
shape, host time increased from 252.0 to 260.3 µs and synchronized
resident time from 214.0 to 214.9 µs. The queued measurement improved.

## Trained SmolLM2 inference

The same official SmolLM2-135M-Instruct checkpoint ran with float32
weights, activations and KV caches. All engines retained the prefix cache,
projected the final prompt row, and synchronized before returning.
`tg32` includes 32 synchronized single-token steps from an empty cache
using fixed IDs. Each process timed seven forwards after warmup. The
table reports ms per forward, including all 32 steps for `tg32`.

| Workload | Previous GoAI | GoAI | PyTorch dynamic cache | PyTorch static cache | MLX |
|---|---:|---:|---:|---:|---:|
| pp1 | 12.273 | 4.942 | 10.739 | 11.068 | 5.548 |
| pp8 | 28.586 | 5.569 | 14.035 | 14.268 | 8.121 |
| pp17 | 29.149 | 6.701 | 17.386 | 17.739 | 8.479 |
| pp32 | 29.276 | 7.237 | 17.640 | 17.830 | 8.583 |
| pp64 | 31.187 | 9.558 | 18.493 | 18.758 | 10.194 |
| pp128 | 34.556 | 14.738 | 21.779 | 22.127 | 13.175 |
| tg32 | 342.896 | 147.047 | 350.990 | 353.198 | 179.597 |

GoAI improved 32-token generation from 93.3 to 217.6 tokens/s.
MLX measured 178.2. For a 128-token prompt MLX measured
13.175 ms against GoAI's 14.738 ms.
PyTorch used Transformers 5.25.1 SDPA with both cache implementations.
MLX LM 0.32.2 used its Llama transformer and tied output head with
last-row slicing. Model loading, tokenization and quality downloads were
outside timing. [Model samples](model-samples.csv).

Three English token sequences at six prompt lengths supplied 884,736
compared logits per engine. The tiled path's largest absolute difference
from the previous GoAI build was 0.00019455, largest per-vector relative L2
distance 1.28049e-05, and largest KL divergence 1.12853e-10 nats. It matched
288 of the 288 greedy continuation tokens. Every engine reproduced
its own logits and continuations in all eight campaigns.
[Per-vector differences, hashes and token IDs](model-quality.csv).

## December 6 model recheck

GoAI revision `aa56358a` ran with Go 1.27.4, cgo, and SIMD. MLX used
the same 0.32.5 and MLX LM 0.32.2 versions as above. The pinned checkpoint,
last-row projection, F32 weights and caches, and warm-up protocol were the
same. The engine order alternated over four paired campaigns. The table
takes the median of each campaign’s seven timed samples, then the median
of the four campaigns.

| Workload | GoAI, ms | MLX, ms | GoAI wins |
|---|---:|---:|---:|
| pp1 | 5.550 | 5.932 | 3/4 |
| pp8 | 4.938 | 8.377 | 4/4 |
| pp17 | 5.780 | 8.882 | 4/4 |
| pp32 | 5.633 | 8.919 | 4/4 |
| pp64 | 6.566 | 10.586 | 4/4 |
| pp128 | 9.237 | 13.224 | 4/4 |
| tg32 | 144.944 | 182.150 | 4/4 |

All 72 top-logit choices and 1,152 greedy continuation tokens matched.
Maximum absolute logit difference was 0.000111 and maximum relative L2
distance was 5.77e-6. [Recheck samples](model-recheck-samples.csv).

## Implementation and reproduction

An 8×8 matrix fragment stays in registers. Larger output tiles reuse each
input fragment across products. With few output tiles, several SIMD
groups share the inner dimension and sum their partials in threadgroup
memory. Large irregular operands can be padded before multiplication.
Each staging buffer is bounded to 16 MiB, is owned by the command buffer
through completion, and is filled again on every call. The output remains
in its original layout. Standalone transposed operands retain the MPS
transpose path. The recorder also supports strided weight bands and
residual accumulation.

Use the shape and token fixtures in the repository. The model revision was
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. The SHA-256 of
`model.safetensors` was
`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`.
Download `config.json` and `model.safetensors` into one directory.
[Official checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).

```sh
export GOTOOLCHAIN=go1.27.4 CGO_ENABLED=1 GOEXPERIMENT=simd
export GOAI_DENSE_MODEL=/path/to/SmolLM2-135M-Instruct
GOAI_DENSE_MATMUL_CSV=/tmp/goai-matrix.csv go test -count=1 -run '^TestMetalDenseMatMulCampaign$' ./internal/benchcompare
python testdata/bench_m2_dense.py --engine torch --output /tmp/torch-matrix.csv
python testdata/bench_m2_dense.py --engine mlx --output /tmp/mlx-matrix.csv
GOAI_DENSE_MODEL_OUT=/tmp/goai-model go test -count=1 -run '^TestDenseLlamaCheckpoint$' ./llamagpu
for engine in mlx torch-static torch-dynamic; do
  python testdata/bench_smollm2_dense.py --engine "$engine" --model "$GOAI_DENSE_MODEL" --output "/tmp/$engine-model"
done
```

For the previous checkout, copy the two Go test fixtures and their shape
and prompt files to the corresponding paths. The optional
`GOAI_DENSE_SHAPES` and `GOAI_DENSE_PROMPTS` variables accept absolute
paths when running standalone test binaries.
