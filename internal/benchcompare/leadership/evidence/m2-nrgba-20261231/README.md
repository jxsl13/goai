# ARM64 straight-alpha image conversion

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1 and
Pillow 12.2.0. ImageTensor takes decoded NRGBA pixels, premultiplies the
channels and returns three normalized float32 planes. Timings include
output allocation. The vector path handles groups of 16 pixels. The
scalar loop still handles tails, purego builds and other architectures.

## Paired Go timings

Medians in milliseconds from five 120 ms samples per build. See the raw
[one-worker](paired-1.txt) and [12-worker](paired-12.txt) logs for
variation and allocation counts.

| Pixels | Workers | Before | After | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 224×224 | 1 | 0.151 | 0.058 | 2.60× |
| 1280×720 | 1 | 2.368 | 0.653 | 3.63× |
| 1920×1080 | 1 | 5.222 | 1.408 | 3.71× |
| 224×224 | 12 | 0.097 | 0.062 | 1.55× |
| 1280×720 | 12 | 0.560 | 0.321 | 1.74× |
| 1920×1080 | 12 | 1.105 | 0.687 | 1.61× |

## Independent 1280×720 comparison

The NumPy implementation indexes a precomputed table by alpha and color
for each channel. Only Go's worker count changes. Medians use five Go
samples and five warmed Python calls. These ratios apply to this lookup
implementation and input. NumPy led on the unchanged single-worker gray
control. All six tensor and resize comparisons at each worker count
matched NumPy and Pillow exactly. TestImageUnitEveryByte also checks
all 65,536 color and alpha pairs against Go's standard color conversion.

| Go workers | NRGBA GoAI ms | NumPy ms | NumPy time / GoAI time |
| ---: | ---: | ---: | ---: |
| [1](compare-1.csv) | 0.595 | 12.801 | 21.51× |
| [12](compare-12.csv) | 0.272 | 13.348 | 49.03× |

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 9932e7ed4
(cd "$tmp/base" && go test -c ./vision -o "$tmp/before.test")
git worktree remove "$tmp/base"
go test ./vision -run TestImageUnitEveryByte
go test -c ./vision -o "$tmp/after.test"
for w in 1 12; do
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkVisionPreprocess$/^nrgba$/.*/tensor' -test.benchmem -test.benchtime=120ms
  done
  python3 testdata/bench_vision_preprocess.py "$tmp/after.test" --workers "$w"
done
```
