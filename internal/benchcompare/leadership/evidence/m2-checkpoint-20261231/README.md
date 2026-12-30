# Checkpointed adapters on Apple M2 Pro

[Raw samples](timings.csv) cover eight interleaved rounds, alternating
which GoAI version ran first. Each sample measured 64 FP32 forward and
backward passes after one warmup. The tables report median microseconds
per pass and decimal MB allocated by Go per pass. The last two time ratios
use updated GoAI as the denominator. The Go allocator metrics exclude
native backend allocations and do not measure peak memory.

Go 1.27.5 darwin/arm64 used eight workers. CPU uses the default cgo-free
build. Accelerate uses the BLAS backend. PyTorch 2.12.1 eager CPU used
eight intra-op threads, autograd.grad and non-reentrant checkpointing with
RNG preservation disabled. The host ran other jobs during the trials.

For the residual block, case names give the token count, checkpoint
placement and trainable set. Plain records all operations. Whole wraps
the block as one segment. Split checkpoints the lookup and residual
projection separately from the adapter branch. Adapter trains only the
rank-eight matrices. Projection also trains the 512 × 512 projection,
and all includes the embedding table. GoAI uses FP32 IDs and PyTorch
uses integer IDs. Repeated IDs exercise scatter accumulation.

IA³ cases give the activation shape, placement and requested gradients.
Scale trains the adapter vector, activation requests only the gradient
going to an earlier layer, and both requests both gradients. Each
framework uses its own native arithmetic for the reduction.

| Backend | Case | Before | After | PyTorch | Before / after | PyTorch / after | MB before | MB after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 16-plain-adapter | 266.56 | 217.11 | 61.02 | 1.23× | 0.28× | 0.311 | 0.277 |
| CPU | 16-plain-projection | 510.30 | 502.08 | 104.87 | 1.02× | 0.21× | 1.644 | 1.627 |
| CPU | 16-plain-all | 1444.61 | 1427.67 | 809.37 | 1.01× | 0.57× | 70.471 | 70.534 |
| CPU | 16-whole-adapter | 1582.32 | 360.65 | 223.51 | 4.39× | 0.62× | 70.769 | 0.477 |
| CPU | 16-whole-projection | 1579.65 | 666.54 | 283.07 | 2.37× | 0.42× | 70.688 | 1.911 |
| CPU | 16-whole-all | 1581.21 | 1569.45 | 1035.21 | 1.01× | 0.66× | 70.672 | 70.775 |
| CPU | 16-split-adapter | 1657.56 | 212.63 | 227.41 | 7.80× | 1.07× | 70.692 | 0.344 |
| CPU | 16-split-projection | 1572.41 | 693.95 | 357.77 | 2.27× | 0.52× | 70.752 | 1.958 |
| CPU | 16-split-all | 1588.61 | 1604.19 | 1098.47 | 0.99× | 0.68× | 70.553 | 70.756 |
| CPU | 256-plain-adapter | 1600.58 | 1150.32 | 412.24 | 1.39× | 0.36× | 4.423 | 3.884 |
| CPU | 256-plain-projection | 1902.21 | 1820.44 | 629.25 | 1.04× | 0.35× | 5.493 | 5.477 |
| CPU | 256-plain-all | 3640.40 | 3204.81 | 1500.68 | 1.14× | 0.47× | 75.306 | 75.270 |
| CPU | 256-whole-adapter | 4141.02 | 2013.07 | 862.06 | 2.06× | 0.43× | 78.594 | 7.120 |
| CPU | 256-whole-projection | 3884.19 | 2704.03 | 1110.74 | 1.44× | 0.41× | 78.660 | 8.778 |
| CPU | 256-whole-all | 3893.43 | 3876.97 | 2004.65 | 1.00× | 0.52× | 78.649 | 78.694 |
| CPU | 256-split-adapter | 4032.54 | 1380.12 | 646.43 | 2.92× | 0.47× | 78.341 | 4.930 |
| CPU | 256-split-projection | 4239.98 | 2796.56 | 1121.97 | 1.52× | 0.40× | 78.378 | 9.217 |
| CPU | 256-split-all | 4304.36 | 4331.17 | 2057.74 | 0.99× | 0.48× | 78.385 | 78.360 |
| CPU | 16x4096-plain-scale | 169.88 | 77.30 | 172.13 | 2.20× | 2.23× | 0.575 | 0.313 |
| CPU | 16x4096-plain-activation | 156.51 | 82.92 | 116.76 | 1.89× | 1.41× | 0.575 | 0.526 |
| CPU | 16x4096-plain-both | 152.47 | 100.95 | 204.16 | 1.51× | 2.02× | 0.575 | 0.575 |
| CPU | 16x4096-checkpoint-scale | 200.75 | 93.50 | 280.36 | 2.15× | 3.00× | 0.838 | 0.576 |
| CPU | 16x4096-checkpoint-activation | 199.87 | 97.39 | 219.94 | 2.05× | 2.26× | 0.838 | 0.788 |
| CPU | 16x4096-checkpoint-both | 201.35 | 140.73 | 335.33 | 1.43× | 2.38× | 0.838 | 0.838 |
| CPU | 256x4096-plain-scale | 1422.30 | 333.72 | 248.02 | 4.26× | 0.74× | 8.439 | 4.245 |
| CPU | 256x4096-plain-activation | 1413.69 | 366.49 | 165.54 | 3.86× | 0.45× | 8.439 | 8.390 |
| CPU | 256x4096-plain-both | 1400.27 | 532.04 | 328.67 | 2.63× | 0.62× | 8.439 | 8.439 |
| CPU | 256x4096-checkpoint-scale | 1628.14 | 521.23 | 363.36 | 3.12× | 0.70× | 12.634 | 8.440 |
| CPU | 256x4096-checkpoint-activation | 1648.56 | 604.43 | 272.95 | 2.73× | 0.45× | 12.634 | 12.585 |
| CPU | 256x4096-checkpoint-both | 1664.27 | 698.86 | 456.74 | 2.38× | 0.65× | 12.634 | 12.634 |
| CPU | 512x11008-plain-scale | 6854.63 | 1539.96 | 1561.18 | 4.45× | 1.01× | 45.229 | 22.685 |
| CPU | 512x11008-plain-activation | 6791.78 | 1414.28 | 883.72 | 4.80× | 0.62× | 45.229 | 45.090 |
| CPU | 512x11008-plain-both | 6755.05 | 2466.46 | 2006.79 | 2.74× | 0.81× | 45.229 | 45.230 |
| CPU | 512x11008-checkpoint-scale | 7695.99 | 2227.61 | 1639.82 | 3.45× | 0.74× | 67.775 | 45.230 |
| CPU | 512x11008-checkpoint-activation | 7792.42 | 2042.64 | 914.89 | 3.81× | 0.45× | 67.775 | 67.635 |
| CPU | 512x11008-checkpoint-both | 7639.76 | 2952.30 | 1939.78 | 2.59× | 0.66× | 67.775 | 67.775 |
| Accelerate | 16-plain-adapter | 178.80 | 104.90 | 61.02 | 1.70× | 0.58× | 0.269 | 0.235 |
| Accelerate | 16-plain-projection | 235.36 | 234.15 | 104.87 | 1.01× | 0.45× | 1.318 | 1.318 |
| Accelerate | 16-plain-all | 992.78 | 975.22 | 809.37 | 1.02× | 0.83× | 68.559 | 68.559 |
| Accelerate | 16-whole-adapter | 977.52 | 184.71 | 223.51 | 5.29× | 1.21× | 68.758 | 0.435 |
| Accelerate | 16-whole-projection | 989.18 | 308.14 | 283.07 | 3.21× | 0.92× | 68.758 | 1.517 |
| Accelerate | 16-whole-all | 986.63 | 1028.49 | 1035.21 | 0.96× | 1.01× | 68.758 | 68.758 |
| Accelerate | 16-split-adapter | 963.94 | 104.55 | 227.41 | 9.22× | 2.18× | 68.759 | 0.302 |
| Accelerate | 16-split-projection | 951.64 | 300.34 | 357.77 | 3.17× | 1.19× | 68.759 | 1.550 |
| Accelerate | 16-split-all | 964.40 | 1010.86 | 1098.47 | 0.95× | 1.09× | 68.759 | 68.759 |
| Accelerate | 256-plain-adapter | 904.81 | 591.04 | 412.24 | 1.53× | 0.70× | 3.725 | 3.200 |
| Accelerate | 256-plain-projection | 1046.13 | 1079.44 | 629.25 | 0.97× | 0.58× | 4.774 | 4.774 |
| Accelerate | 256-plain-all | 2008.35 | 1989.72 | 1500.68 | 1.01× | 0.75× | 73.981 | 73.981 |
| Accelerate | 256-whole-adapter | 2448.36 | 1152.81 | 862.06 | 2.12× | 0.75× | 77.138 | 6.357 |
| Accelerate | 256-whole-projection | 2458.67 | 1615.05 | 1110.74 | 1.52× | 0.69× | 77.138 | 7.930 |
| Accelerate | 256-whole-all | 2483.30 | 2565.41 | 2004.65 | 0.97× | 0.78× | 77.138 | 77.138 |
| Accelerate | 256-split-adapter | 2486.74 | 724.24 | 646.43 | 3.43× | 0.89× | 77.138 | 4.257 |
| Accelerate | 256-split-projection | 2606.86 | 1661.44 | 1121.97 | 1.57× | 0.68× | 77.138 | 8.455 |
| Accelerate | 256-split-all | 2568.83 | 2658.64 | 2057.74 | 0.97× | 0.77× | 77.138 | 77.138 |
