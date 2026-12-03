# Float64 masked diffusion on M2 Pro

GoAI and PyTorch 2.15.0 eager CPU generated 32 tokens in eight greedy rounds
from identical seeded float64 weights. The model has one layer, width 32 and
four attention heads. Both engines projected only the masked rows. PyTorch
used packed QKV, scaled dot-product attention, and reusable logits. GoAI
used Go 1.27.4, CGO disabled and `GOEXPERIMENT=simd`. The host was a 32 GiB
Apple M2 Pro running macOS 27.0.1.

At each thread count, six rotating batches of ten generations measured GoAI
and two PyTorch confidence implementations. The table gives median milliseconds
per generation and the faster PyTorch median (softmax or logsumexp) at that
thread count. Both PyTorch implementations produced the same token IDs as GoAI.

| Threads | GoAI, 4,096 vocab | PyTorch, 4,096 | GoAI, 32,768 vocab | PyTorch, 32,768 |
|---:|---:|---:|---:|---:|
| 1 | 3.777 | 3.273 | 22.835 | 22.149 |
| 2 | 3.053 | 3.229 | 13.110 | 15.323 |
| 3 | 2.656 | 2.825 | 10.794 | 12.646 |
| 4 | 2.549 | 2.705 | 9.071 | 11.662 |
| 5 | 2.654 | 3.202 | 8.705 | 11.588 |
| 6 | 2.763 | 3.535 | 8.098 | 11.256 |
| 7 | 2.778 | 3.669 | 7.758 | 11.065 |
| 8 | 2.779 | 3.699 | 7.510 | 11.971 |
| 9 | 2.726 | 4.015 | 8.800 | 13.080 |
| 10 | 2.799 | 4.106 | 8.026 | 12.320 |
| 11 | 2.784 | 4.314 | 8.184 | 12.750 |
| 12 | 2.742 | 4.406 | 8.421 | 12.866 |

GoAI led both sizes at every setting from two through twelve threads. PyTorch
led at one thread. The fastest observed 4,096-vocabulary medians both used
four threads. At 32,768, GoAI's fastest setting used eight threads and
PyTorch's used seven.

## Within-GoAI comparison

Seven fresh-process pairs per SIMD thread setting alternated the previous
build (`ea14ef54`) and the updated build, reversing order on successive
campaigns. These Go benchmarks timed 300 ms per shape. The table gives
medians in milliseconds per generation.

| Threads | Previous, 4,096 | Updated, 4,096 | Previous, 32,768 | Updated, 32,768 |
|---:|---:|---:|---:|---:|
| 1 | 6.115 | 3.685 | 40.524 | 22.587 |
| 4 | 3.239 | 2.405 | 13.671 | 8.849 |
| 8 | 3.377 | 2.660 | 9.977 | 7.043 |
| 12 | 3.338 | 2.630 | 10.898 | 7.657 |

Five portable control pairs at four threads measured 3.837 and 3.943 ms for
4,096, and 15.445 and 15.339 ms for 32,768. At twelve threads those pairs
measured 4.499 and 4.433 ms, and 12.709 and 12.445 ms. The smaller
four-thread control changed direction between pairs. The portable builds
use scalar `math.Exp`. The [584 measurements](samples.csv) include these
controls, both PyTorch implementations, and allocation counts for Go A/B.

## Precision and reproduction

On ARM64 SIMD, the exponential sum uses the same range reduction, fused
operations and rational approximation as Go's ARM64 `math.Exp` for inputs in
[-700, 0]. It adds results in input order. Other input ranges call
`math.Exp` directly. Tests compare output bits and ordered sums with scalar
Go, including range-reduction boundaries, underflow, exceptional values,
odd lengths and an aliased output buffer. Float64 CPU attention stores the
individual exponentials. Generation confidence requires only their sum.

Build GoAI and run the live comparison using Python with PyTorch 2.15.0.

```sh
CGO_ENABLED=0 GOEXPERIMENT=simd go test -c -o /tmp/goai-diffusion.test ./nlp
for threads in 1 2 3 4 5 6 7 8 9 10 11 12; do
  GOMAXPROCS=$threads python testdata/bench_diffusion_torch.py /tmp/goai-diffusion.test
done
```
