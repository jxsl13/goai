# RGB tensor conversion and normalization on Apple M2 Pro

Go 1.27.5 darwin/arm64, Python 3.14.7, NumPy 2.5.1 and Pillow 12.2.0.
These measurements cover decoded images in memory. The normalization
input is a fixed-seed opaque RGBA image converted to float32 NCHW
samples, then cast to float64 for the double precision cases. The full
image has 1280×720 pixels. The crop is a 1120×640 view starting at
(80, 40). The transpose swaps the spatial axes of the full image.
All implementations return a fresh contiguous array in the input dtype.

## Normalization

Each entry is the median time per image in milliseconds. NumPy subtracts
the channel means into a new C-order array, then divides in place by the
channel standard deviations. Go uses five 120 ms benchmark samples.
NumPy uses five calls after warm-up. Input creation, file I/O and equality
checks are outside the timed regions. GOMAXPROCS controls Go workers.
NumPy uses its defaults. The two comparisons ran separately on a shared
machine. The small single-worker float64 crop difference is inconclusive.

| Input | GoAI 1 worker | NumPy | GoAI 12 workers | NumPy |
| --- | ---: | ---: | ---: | ---: |
| float32 full | 0.444 | 0.618 | 0.355 | 0.555 |
| float32 crop | 0.497 | 0.620 | 0.354 | 0.652 |
| float32 transpose | 0.915 | 2.608 | 0.496 | 2.549 |
| float64 full | 0.952 | 1.165 | 0.591 | 1.502 |
| float64 crop | 1.211 | 1.239 | 0.724 | 1.275 |
| float64 transpose | 2.675 | 3.428 | 1.047 | 3.379 |

The [one-worker](normalize-1.csv) and [12-worker](normalize-12.csv)
comparisons check every value. The [paired one-worker](paired-1.txt)
and [paired 12-worker](paired-12.txt) logs include five samples each
against ac7873ff7. With 12 workers the six normalization medians improved
by 3.81× to 8.75×. Float64 transpose allocation fell from 44.2 MB to
22.1 MB per call. The portable implementation also reads the view directly.
ARM64 adds vector math for contiguous rows and four-row blocks of spatial
transposes whose output width is a multiple of four.

## Tensor conversion

The [one-worker](preprocess-1.csv) and [12-worker](preprocess-12.csv)
runs repeat the [earlier conversion and resize protocol](../m2-vision-preprocessing-20261230/README.md).
With one worker, RGBA conversion took 0.499 ms versus 1.205 ms in NumPy,
and gray conversion took 0.425 ms versus 0.631 ms. Both match the
reference exactly for all byte values. The NRGBA and YCbCr paths are
unchanged. Their single-worker medians in the paired runs rose by 3.5%
and 2.3% respectively, with considerable run-to-run variation.

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" ac7873ff7
cp vision/normalize_bench_test.go "$tmp/base/vision/"
(cd "$tmp/base" && go test -c ./vision -o "$tmp/before.test")
rm "$tmp/base/vision/normalize_bench_test.go"
git worktree remove "$tmp/base"
go test -c ./vision -o "$tmp/after.test"
for phase in before after; do
  mkdir "$tmp/$phase"
  GOAI_VISION_COMPARE_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run TestExportVision
done
diff -qr "$tmp/before" "$tmp/after"
for w in 1 12; do
  for phase in before after after before before after after before before after; do
    echo "$phase"
    GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench 'VisionNormalize|VisionPreprocess/.*/1280/tensor' -test.benchmem -test.benchtime=120ms
  done
  for op in normalize preprocess; do
    python3 "testdata/bench_vision_$op.py" "$tmp/after.test" --workers "$w"
  done
done
```
