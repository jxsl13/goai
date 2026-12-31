# Shared embedding gradients on Apple M2 Pro

[Main samples](timings.csv) cover eight interleaved rounds. Each sample
measured 16 forward and backward passes after one warmup, reversing the
order of Go binaries every other round. The table gives median times in
microseconds and decimal MB of Go allocations per pass. The last two time
ratios use updated GoAI as the denominator.

Go 1.27.5 darwin/arm64 ran the default CPU build with cgo disabled and
the BLAS build with Accelerate. Go used eight workers and PyTorch 2.12.1
eager CPU used eight intra-op threads. All cases used FP32 weights, dense
gradients and native backend arithmetic. GoAI uses FP32 IDs and PyTorch
uses integer IDs. Other tasks shared the host during measurements.

The v, d, t and s fields give vocabulary size, width, tokens per segment
and segment count. Each segment has an independent index tensor with
repeated IDs. The acttrue cases apply SiLU before concatenation. Cases
without s use the same table as the output projection, then compute mean
cross entropy. PyTorch uses a transpose view for that projection while
GoAI materializes its differentiable transpose. Neither includes an
optimizer update. The 16-split-all case is the fully trainable residual
block from the checkpoint study.

| Backend | Case | Before | After | PyTorch | Before / after | PyTorch / after | MB before | MB after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 16-split-all | 2502.17 | 2609.06 | 1147.10 | 0.96× | 0.44× | 70.803 | 70.585 |
| CPU | v32768-d512-t64-s1-actfalse | 719.95 | 731.97 | 691.23 | 0.98× | 0.94× | 67.241 | 67.241 |
| CPU | v32768-d512-t64-s2-actfalse | 4383.54 | 955.58 | 2694.38 | 4.59× | 2.82× | 202.116 | 67.903 |
| CPU | v32768-d512-t64-s8-actfalse | 19987.55 | 1303.46 | 14198.18 | 15.33× | 10.89× | 1009.793 | 70.299 |
| CPU | v32768-d512-t64-s8-acttrue | 22776.40 | 4294.25 | 14743.69 | 5.30× | 3.43× | 1011.895 | 72.400 |
| CPU | v8192-d256-t512-s8-acttrue | 10247.09 | 5899.65 | 3750.39 | 1.74× | 0.64× | 146.819 | 29.540 |
| CPU | v4096-d128-t16-s32-acttrue | 7068.57 | 1328.09 | 5347.66 | 5.32× | 4.03× | 133.508 | 3.488 |
| CPU | v8192-d256-t8 | 6277.61 | 4081.64 | 1252.09 | 1.54× | 0.31× | 57.632 | 38.062 |
| CPU | v32768-d512-t16 | 42442.48 | 28948.98 | 7779.52 | 1.47× | 0.27× | 424.236 | 281.485 |
| Accelerate | 16-split-all | 1709.18 | 1830.63 | 1147.10 | 0.93× | 0.63× | 68.759 | 68.759 |
| Accelerate | v32768-d512-t64-s1-actfalse | 811.99 | 774.32 | 691.23 | 1.05× | 0.89× | 67.241 | 67.241 |
| Accelerate | v32768-d512-t64-s2-actfalse | 4312.62 | 899.27 | 2694.38 | 4.80× | 3.00× | 202.116 | 67.903 |
| Accelerate | v32768-d512-t64-s8-actfalse | 20067.25 | 1348.14 | 14198.18 | 14.89× | 10.53× | 1009.793 | 70.299 |
| Accelerate | v32768-d512-t64-s8-acttrue | 23100.03 | 4046.55 | 14743.69 | 5.71× | 3.64× | 1011.895 | 72.400 |
| Accelerate | v8192-d256-t512-s8-acttrue | 10268.68 | 6058.54 | 3750.39 | 1.69× | 0.62× | 146.819 | 29.540 |
| Accelerate | v4096-d128-t16-s32-acttrue | 7174.09 | 1344.57 | 5347.66 | 5.34× | 3.98× | 133.508 | 3.488 |
| Accelerate | v8192-d256-t8 | 4767.16 | 2674.28 | 1252.09 | 1.78× | 0.47× | 42.798 | 25.958 |
| Accelerate | v32768-d512-t16 | 32454.85 | 19377.06 | 7779.52 | 1.67× | 0.40× | 340.895 | 206.310 |

[Longer control samples](controls.csv) use the same binaries and order,
with 128 iterations per case over eight rounds. These controls have a
single embedding lookup, so there is no second scatter to eliminate.

| Backend | Control | Before (µs) | After (µs) |
| --- | --- | ---: | ---: |
| CPU | 16-split-all | 1748.27 | 1724.48 |
| Accelerate | 16-split-all | 1067.62 | 1079.18 |
| CPU | 64 tokens, one lookup | 644.63 | 644.72 |
| Accelerate | 64 tokens, one lookup | 650.03 | 656.10 |
