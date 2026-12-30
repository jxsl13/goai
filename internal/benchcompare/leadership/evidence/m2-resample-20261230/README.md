# ARM64 image resampling

Apple M2 Pro, Go 1.27.5 darwin/arm64, Python 3.14.7, NumPy 2.5.1,
Pillow 12.2.0. The [input and output protocol](../m2-vision-preprocessing-20261230/README.md)
is unchanged. The benchmarks start with decoded images in memory and
produce packed RGB bytes at 224×224, including color conversion.
All external comparisons matched every byte or float.

## 1280×720 resize against Pillow

Median milliseconds from five 120 ms Go samples and five warmed Pillow
calls. The worker setting controls Go. Pillow runs with library defaults.
See the [one-worker](compare-1.csv) and [12-worker](compare-12.csv) results.

| Input | Go workers | GoAI ms | Pillow ms | Pillow time / GoAI time |
| --- | ---: | ---: | ---: | ---: |
| Opaque RGBA | 1 | 2.109 | 4.624 | 2.19× |
| Gray | 1 | 0.563 | 1.002 | 1.78× |
| Straight alpha NRGBA | 1 | 1.840 | 4.230 | 2.30× |
| Opaque RGBA | 12 | 0.495 | 4.249 | 8.58× |
| Gray | 12 | 0.234 | 1.001 | 4.28× |
| Straight alpha NRGBA | 12 | 0.452 | 4.228 | 9.36× |

The CSV files also include tensor conversion, where NumPy still led on
single-worker RGBA and Gray. YCbCr is checked against Go's standard color
conversions in the vision tests and has no external timing here.

## Paired Go results

Median milliseconds for 1920×1080 resize against 7ad556029.
Five runs per revision. Logs include 720p and same-size 224×224 controls
for [one worker](paired-1.txt) and [12 workers](paired-12.txt).

| Input | Before 1 | After 1 | Before 12 | After 12 |
| --- | ---: | ---: | ---: | ---: |
| Opaque RGBA | 11.740 | 4.176 | 1.808 | 0.832 |
| Gray | 4.002 | 1.007 | 0.827 | 0.352 |
| NRGBA | 10.715 | 3.538 | 1.706 | 0.736 |
| YCbCr 4:2:0 | 29.003 | 21.526 | 3.801 | 2.901 |

The vector implementation pads horizontal coefficient windows to groups of
eight and can allocate additional coefficient storage. It applies to ARM64
builds without the purego tag. The scalar implementation handles short
rows and is the reference for randomized bilinear and bicubic comparisons.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 7ad556029
(cd "$tmp/base" && go test -c ./vision -o "$tmp/before.test")
git worktree remove "$tmp/base"
go test -c ./vision -o "$tmp/after.test"
for w in 1 12; do
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkVisionPreprocess$/.*/.*/resize' -test.benchmem -test.benchtime=120ms
  done
  python3 testdata/bench_vision_preprocess.py "$tmp/after.test" --workers "$w"
done
```
