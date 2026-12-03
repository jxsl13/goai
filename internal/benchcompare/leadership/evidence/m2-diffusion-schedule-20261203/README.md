# Repeated mask counts in diffusion generation

The linear schedule can immediately remask every token it proposes. With
fixed model parameters, the next denoiser input is then identical. Greedy
generation can visit just the productive mask counts. Stochastic generation
reuses that forward result and consumes the random decisions for each
discarded token, including the optional XTC decision.

Eight paired M2 Pro campaigns compared GoAI at `0d3dd479` with the updated
generator. Each benchmark process generated 128 samples with the same model
and sampler seeds. Build order alternated between campaigns. The host ran
macOS 27.0.1 with 32 GiB RAM. Both binaries used Go 1.27.4, CGO disabled and
four Go workers.

The model has one float64 layer, width 32, four heads and vocabulary 4,096.
The table reports median milliseconds per 16-token generation. The portable
and ARM64 SIMD builds ran the same workload.

| Build | Requested rounds | Previous greedy | Updated greedy | Previous stochastic | Updated stochastic |
|---|---:|---:|---:|---:|---:|
| Portable | 8 | 2.604 | 2.476 | 6.156 | 5.987 |
| Portable | 16 | 5.327 | 4.856 | 11.917 | 11.584 |
| Portable | 32 | 10.252 | 4.913 | 23.777 | 11.574 |
| Portable | 64 | 20.748 | 5.023 | 46.092 | 11.520 |
| ARM64 SIMD | 8 | 1.838 | 1.885 | 3.921 | 3.959 |
| ARM64 SIMD | 16 | 3.767 | 3.978 | 7.737 | 7.869 |
| ARM64 SIMD | 32 | 7.739 | 4.004 | 15.265 | 7.857 |
| ARM64 SIMD | 64 | 14.663 | 3.966 | 29.396 | 7.810 |

At 64 requested rounds, the schedule reaches zero masks on round 63 and
visits 16 distinct inputs. The updated implementation runs 16 forwards.
Portable stochastic allocations fell from about 8.17 to 2.47 MB/generation.
The benefit depends on repeated mask counts.

For the 32-token, eight-round controls at vocabularies 4,096 and 32,768,
the portable medians changed from 3.887 to 3.880 ms and from 15.186 to
15.239 ms. The SIMD medians changed from 2.372 to 2.375 ms and from 8.776
to 8.809 ms. The shorter eight- and sixteen-round SIMD controls were slower
in the main campaign. Eight further pairs isolated those greedy controls,
measuring 1.688 versus 1.713 ms and 3.552 versus 3.586 ms.
[All schedule samples](samples.csv) and [isolated controls](isolated-controls.csv).

Seeded tests compare tokens against the observed, uncompressed schedule and
check the following random draw. They cover greedy sampling, temperature
sampling, top-k with XTC, disabled XTC, and an enabled XTC decision with no
candidates to remove. The observer retains the original round indices.

```sh
GOMAXPROCS=4 CGO_ENABLED=0 go test -run '^$' -bench '^BenchmarkDiffusionSchedule$' -benchtime=128x -benchmem ./nlp
GOMAXPROCS=4 CGO_ENABLED=0 GOEXPERIMENT=simd go test -run '^$' -bench '^BenchmarkDiffusionSchedule$' -benchtime=128x -benchmem ./nlp
```
