# Supervised vocabulary rows on Apple M2 Pro

[Raw samples](timings.csv) cover eight interleaved rounds. Each sample
measured six forward and backward passes after one warmup, reversing
Go variant order every other round. Times are median milliseconds per
pass. Decimal MB measures Go allocations per pass, excluding any native
backend allocations. The host also ran background workloads.

Go 1.27.5 darwin/arm64 ran the default CPU build with cgo disabled
and the BLAS build with Accelerate. Go used eight workers and eager
PyTorch 2.12.1 CPU used eight intra-op threads. No optimizer was timed.

## FP64 one-block models

Each model has width 64, four heads, a 256-wide feed-forward network
and an 8192-way output. Inputs, parameters and labels are deterministic.
Each pass trains all parameters. The original implementation gathered
rows after projection. Both the updated model and PyTorch select hidden
states before projection. Diffusion uses 128 positions with the indicated
mask count. Coconut uses a 120-token question, one chain token and seven
answer tokens. At stage one the extra backbone pass feeds a latent state
back into the sequence. PyTorch uses scaled dot-product attention.

| Case | Before | After | PyTorch selected | Before / after | MB before | MB after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| diffusion-8 | 5.857 | 3.357 | 2.490 | 1.74× | 36.654 | 18.747 |
| diffusion-64 | 6.422 | 4.507 | 3.227 | 1.42× | 42.898 | 21.865 |
| diffusion-128 | 7.810 | 6.582 | 4.443 | 1.19× | 50.938 | 34.899 |
| coconut-0 | 6.328 | 3.425 | 2.592 | 1.85× | 39.800 | 18.804 |
| coconut-1 | 8.110 | 4.978 | 4.096 | 1.63× | 44.705 | 20.067 |

## FP32 projection and loss

Here n is the token count, k the supervised count, tied indicates a
[vocab,width] embedding table, and frozen requests just the hidden gradient.
All fixtures have width 128 and vocabulary size 8192. Targets are aligned
with prediction rows and prompt labels are −100. Dense GoAI and PyTorch
project all rows and apply ignore-index cross entropy. Selected GoAI and
PyTorch include finding the active indices, selecting hidden rows and
backpropagating into the full hidden tensor. GoAI skips compaction if
all rows are active. PyTorch's selected arm uses nonzero and index_select.
The all-ignored case tests NaN mean and zero gradients.

| Backend | Case | Dense | Selected | Torch dense | Torch selected | Dense / selected | Torch selected / selected | MB dense | MB selected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | n2048-k1-tiedfalse-frozentrue | 33.461 | 0.361 | 16.287 | 0.206 | 92.59× | 0.57× | 271.649 | 1.158 |
| Accelerate | n2048-k1-tiedfalse-frozentrue | 9.730 | 0.189 | 16.287 | 0.206 | 51.52× | 1.09× | 135.429 | 1.130 |
| CPU | n2048-k8-tiedfalse-frozenfalse | 36.590 | 1.401 | 23.890 | 0.640 | 26.12× | 0.46× | 275.557 | 5.914 |
| Accelerate | n2048-k8-tiedfalse-frozenfalse | 16.568 | 0.760 | 23.890 | 0.640 | 21.81× | 0.84× | 139.678 | 5.863 |
| CPU | n512-k16-tiedfalse-frozenfalse | 10.399 | 1.506 | 5.255 | 0.735 | 6.90× | 0.49× | 74.945 | 5.699 |
| Accelerate | n512-k16-tiedfalse-frozenfalse | 4.498 | 0.859 | 5.255 | 0.735 | 5.24× | 0.86× | 38.168 | 5.565 |
| CPU | n512-k256-tiedfalse-frozenfalse | 15.586 | 8.912 | 5.554 | 2.859 | 1.75× | 0.32× | 74.567 | 23.314 |
| Accelerate | n512-k256-tiedfalse-frozenfalse | 7.212 | 4.275 | 5.554 | 2.859 | 1.69× | 0.67× | 38.190 | 21.513 |
| CPU | n512-k512-tiedfalse-frozenfalse | 15.279 | 16.470 | 5.628 | 5.753 | 0.93× | 0.35× | 73.060 | 74.723 |
| Accelerate | n512-k512-tiedfalse-frozenfalse | 8.571 | 8.240 | 5.628 | 5.753 | 1.04× | 0.70× | 38.086 | 38.032 |
| CPU | n512-k16-tiedtrue-frozenfalse | 12.369 | 1.441 | 5.678 | 0.587 | 8.59× | 0.41× | 109.549 | 7.411 |
| Accelerate | n512-k16-tiedtrue-frozenfalse | 4.447 | 0.681 | 5.678 | 0.587 | 6.53× | 0.86× | 38.174 | 5.609 |
| CPU | n512-k16-tiedtrue-frozentrue | 7.653 | 1.025 | 4.410 | 0.516 | 7.46× | 0.50× | 68.944 | 3.473 |
| Accelerate | n512-k16-tiedtrue-frozentrue | 2.799 | 0.491 | 4.410 | 0.516 | 5.70× | 1.05× | 33.935 | 1.343 |
| CPU | n512-k0-tiedtrue-frozenfalse | 11.407 | 0.126 | 5.609 | 0.161 | 90.27× | 1.27× | 108.810 | 4.593 |
| Accelerate | n512-k0-tiedtrue-frozenfalse | 3.673 | 0.221 | 5.609 | 0.161 | 16.63× | 0.73× | 38.030 | 4.593 |

[Longer CPU controls](controls.csv) used 64 iterations per sample over
eight rounds in alternating order. With all 512 rows supervised the
existing dense path took 15.326 ms and the new helper took 15.166 ms.
The single-row FP32 matrix product in BenchmarkGemmDirF32_1x2048x2048
fell from 0.841 to 0.313 ms when independent columns were distributed
across workers. Both versions use ordered FP64 accumulation.
