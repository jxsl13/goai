# Offline search for Metal kernel forms

December 23, 2026, [#2449](https://github.com/jxsl13/goai/issues/2449).
MacBook Pro, M2 Pro with a 19-core GPU, 32 GiB, macOS 27.0, Go 1.27.5.

`internal/kernelsearch` times different forms of a kernel on the machine it
runs on. It is a developer tool. One of its three probes found a faster
kernel, which now runs on M2 Pro:

| Probe | Result |
|---|---|
| Q8_0 products of one input row | faster for narrow shapes, adopted |
| Metal 4 `matmul2d` for expert products | equal to SIMD-group matrices, not adopted |
| Staggered start addresses of parallel experts | no effect, not adopted |

## Method

- Each form is compared with a float64 reference first. A form is rejected
  when an output differs by more than 0.000001 of the sum of its absolute
  products.
- One form leaves out the last weight block on purpose. The tool fails if the
  comparison accepts it.
- Weights cycle through 1.5 GB, so they are not in a cache. The forms take
  turns, and the tables show medians of 31 runs of GPU time.
- The shape of 544 inputs and 1,031 outputs was not used to choose a form.

## Q8_0 products of one input row

`go run ./internal/kernelsearch q8`. Two SIMD groups per threadgroup, one
output row each. The forms differ in how many of the 32 lanes share a block of
32 weights. Milliseconds for all matrices, lower is better:

| Inputs × outputs | Matrices | 32 lanes | 8 lanes | 4 lanes | Before this change |
|---|---:|---:|---:|---:|---|
| 256 × 1,024 | 100 | 0.801 | 0.543 | 0.530 | 32 lanes |
| 512 × 512 | 100 | 0.582 | 0.390 | 0.364 | 32 lanes |
| 512 × 2,048 | 40 | 0.507 | 0.330 | 0.329 | 32 lanes |
| 1,024 × 1,024 | 100 | 1.285 | 0.851 | 0.859 | 32 lanes |
| 1,024 × 3,584 | 60 | 2.143 | 1.430 | 1.390 | 32 lanes |
| 2,048 × 512 | 100 | 1.779 | 0.943 | 0.830 | 8 lanes |
| 2,048 × 4,096 | 30 | 2.375 | 1.511 | 1.500 | 8 lanes |
| 2,048 × 8,192 | 40 | 5.752 | 3.832 | 3.814 | 8 lanes |
| 4,096 × 512 | 60 | 2.038 | 1.051 | 0.914 | 8 lanes |
| 4,096 × 1,024 | 60 | 2.608 | 1.701 | 1.725 | 8 lanes |
| 4,096 × 2,048 | 40 | 3.228 | 2.091 | 2.125 | 8 lanes |
| 544 × 1,031, held back | 40 | 0.315 | 0.233 | 0.226 | 32 lanes |

Four lanes per block now serve one input row from 256 inputs and 256 outputs.
**Two shapes with 4,096 inputs get 1.4% and 1.6% slower.** That is about 0.03 ms
in a step of 20 ms, so they have no rule of their own.

Other forms did not help enough:

| Form | Result |
|---|---|
| Block count compiled into the kernel | 0 to 4% faster, needs one pipeline per width |
| One SIMD group per threadgroup | up to 20% slower |
| Four SIMD groups per threadgroup | within 5% |
| Two or four output rows per SIMD group | from 3% faster to twice as slow |
| Products in half precision | same time, rejected for its error |

The shared-expert down matrix of 512 × 2,048 reached 73 to 88 GB/s before and
120 to 136 GB/s now. The remaining distance to the 185 GB/s of wide matrices is
probably the fixed cost of a dispatch, since reading one such matrix takes only
about 7 microseconds.

### Whole decode steps

`05993bf45` against this change, one stream, greedy, no speculation, builds in
alternating order. Two replies per launch, medians in tokens per second:

| Model | Launches per build | Before | After | Gain |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_M | 6 | 49.33 (49.10–50.78) | 50.03 (49.35–50.58) | 1.014 |
| Qwen3 0.6B Q8_0 | 4 | 158.98 (153.65–159.78) | 177.37 (172.16–181.56) | 1.116 |

The texts matched. Qwen3.6-35B-A3B keeps 250 of its matrices in Q8_0. The second
model is the Qwen3 reranker, used as a text generator.

## Metal 4 `matmul2d`

`go run ./internal/kernelsearch matmul`, macOS 26 or newer. Half-precision
inputs of 2,048 channels times 32 matrices with 512 outputs. "Split" means that
four SIMD groups divide the inner dimension. Milliseconds:

| Rows | `matmul2d` 32 × 32 | `matmul2d` split | Matrices 32 × 32 | Matrices split |
|---:|---:|---:|---:|---:|
| 32 | 2.951 | 1.434 | 4.710 | 1.351 |
| 64 | 2.927 | 1.410 | 4.550 | 1.415 |
| 128 | 2.957 | 2.161 | 4.522 | 2.108 |
| 256 | 5.067 | 3.965 | 4.631 | 3.993 |
| 512 | 7.479 | 7.313 | 7.716 | 7.043 |

With the split, `matmul2d` is between 1% faster and 6% slower. It also
expects expanded weights, while the expert kernels of goai read Q4_K blocks
directly. The M2 has no neural accelerators in its GPU cores, for which Apple
designed this operation.

## Staggered experts

`go run ./internal/kernelsearch offsets`. An expert matrix of 512 × 2,048 Q4_K
weights has 589,824 bytes, 9 × 64 KiB, so eight experts read in parallel start
at the same offset within 64 KiB. The probe reads eight experts per layer and
shifts each by a further 0 to 24 KiB:

| Shift per expert | Experts one after the other | Rows of all experts in turn |
|---:|---:|---:|
| 0 | 167.0 GB/s | 166.8 GB/s |
| 2 KiB | 166.6 GB/s | 165.9 GB/s |
| 4 KiB | 166.7 GB/s | 166.1 GB/s |
| 8 KiB | 166.8 GB/s | 166.5 GB/s |
| 16 KiB | 167.1 GB/s | 166.6 GB/s |
| 24 KiB | 166.6 GB/s | 166.5 GB/s |

All values are within 0.7%, about the spread of repeated runs.
