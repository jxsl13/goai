# JPEG color conversion and reusable image planes

Apple M2 Pro, Go 1.27.5 darwin/arm64, Apple Clang 21.0.0, NumPy
2.5.1 and Pillow 12.2.0. The [fixtures](../../../../../vision/preprocess_bench_test.go)
use decoded, deterministic random pixels. The YCbCr case uses 4:2:0
chroma. JPEG entropy decoding and file I/O are outside the timings.

The ARM64 path converts sixteen pixels per iteration. It expands one
chroma sample per one, two or four luma samples, uses the standard
library's fixed-point rounding and saturates to bytes before emitting
RGB or float32 planes. The portable path clips with integer masks.
The new ImageTensorInto API reuses output capacity across all formats.

## Paired YCbCr measurements

Median microseconds over three interleaved 100 ms samples per build.
Ratios divide prior (50c1b5ff0) by new time for the same operation.
Tensor and resize include output allocation. Reuse excludes the
preallocated destination and reports remaining bytes per operation.
Resize returns packed RGB at 224×224. For a 224×224 source this
measures conversion alone. The final two ratios use purego builds.
All other columns use native ARM64.

| Size | Workers | Prior tensor | New tensor | Ratio | Reuse | Reuse B/op | Prior resize | New resize | Ratio | Pure tensor | Pure resize |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 224x224 | 1 | 449.2 | 56.0 | 8.02× | 25.5 | 352 | 404.4 | 23.1 | 17.48× | 2.75× | 2.98× |
| 224x224 | 12 | 157.3 | 60.9 | 2.58× | 20.3 | 368 | 112.2 | 26.1 | 4.29× | 1.49× | 1.71× |
| 1280x720 | 1 | 8076.5 | 571.1 | 14.14× | 433.9 | 352 | 9147.3 | 1907.8 | 4.79× | 3.10× | 1.71× |
| 1280x720 | 12 | 1272.0 | 310.0 | 4.10× | 112.4 | 368 | 1419.7 | 525.5 | 2.70× | 1.96× | 1.45× |
| 1920x1080 | 1 | 18394.0 | 1253.2 | 14.68× | 955.3 | 352 | 20304.5 | 3889.7 | 5.22× | 3.08× | 1.76× |
| 1920x1080 | 12 | 2644.6 | 632.2 | 4.18× | 249.7 | 368 | 2868.4 | 876.5 | 3.27× | 2.14× | 1.55× |

For 720p YCbCr with one worker, reusing the tensor output lowered
allocation traffic from 11,059,552 bytes to 352 bytes per call.
The ARM64 conversion also combines scaling and conversion for
other formats. Single-worker RGBA tensor extraction improved by
1.15–1.17×. Grayscale was close to parity, with a 0.98× ratio on
the twelve-worker 1080p allocating path.
The raw logs below include all four formats.

## Independent 1280×720 measurements

The [driver](../../../../../testdata/bench_vision_preprocess.py)
times five Go samples targeting 120 ms and five Python calls after
warm-up. Each ratio divides reference time by GoAI time. Times are
median microseconds. The worker setting controls Go only.

For YCbCr, NumPy broadcasts chroma over 2×2 tiles with the same
integer coefficients as Go. The resize reference converts those
planes to packed bytes before passing the result to Pillow.
NumPy uses intermediate arrays even when the final output is reused.
The [compiled control](../../../../../testdata/bench_vision_ycbcr.cpp)
converts directly to reusable float32 planes in one C++ thread,
with 51 timed conversions after warm-up. It provides a comparison
without Python overhead or intermediate image arrays.

| Format | Operation | Go workers | Reference | GoAI | Reference time | Ratio |
|---|---|---:|---|---:|---:|---:|
| rgba | tensor | 1 | NumPy | 386.0 | 1082.4 | 2.80× |
| rgba | resize | 1 | Pillow | 1915.9 | 4224.8 | 2.21× |
| rgba | reuse | 1 | NumPy | 238.6 | 1098.0 | 4.60× |
| gray | tensor | 1 | NumPy | 336.5 | 522.3 | 1.55× |
| gray | resize | 1 | Pillow | 500.3 | 993.2 | 1.99× |
| gray | reuse | 1 | NumPy | 192.9 | 585.5 | 3.03× |
| nrgba | tensor | 1 | NumPy | 507.4 | 12883.1 | 25.39× |
| nrgba | resize | 1 | Pillow | 1640.4 | 4210.8 | 2.57× |
| nrgba | reuse | 1 | NumPy | 358.9 | 12886.7 | 35.90× |
| ycbcr | reuse | 1 | C++ | 445.8 | 531.1 | 1.19× |
| ycbcr | tensor | 1 | NumPy | 584.2 | 4798.1 | 8.21× |
| ycbcr | resize | 1 | NumPy+Pillow | 1895.0 | 9248.4 | 4.88× |
| ycbcr | reuse | 1 | NumPy | 445.8 | 4750.9 | 10.66× |
| rgba | tensor | 12 | NumPy | 304.7 | 1086.0 | 3.56× |
| rgba | resize | 12 | Pillow | 495.4 | 4249.6 | 8.58× |
| rgba | reuse | 12 | NumPy | 90.7 | 1101.3 | 12.14× |
| gray | tensor | 12 | NumPy | 284.9 | 529.6 | 1.86× |
| gray | resize | 12 | Pillow | 229.0 | 1002.2 | 4.38× |
| gray | reuse | 12 | NumPy | 84.3 | 604.5 | 7.17× |
| nrgba | tensor | 12 | NumPy | 307.1 | 12856.3 | 41.86× |
| nrgba | resize | 12 | Pillow | 446.4 | 4213.5 | 9.44× |
| nrgba | reuse | 12 | NumPy | 104.9 | 12854.4 | 122.56× |
| ycbcr | reuse | 12 | C++ | 111.7 | 531.2 | 4.76× |
| ycbcr | tensor | 12 | NumPy | 308.4 | 4772.2 | 15.47× |
| ycbcr | resize | 12 | NumPy+Pillow | 522.0 | 9246.2 | 17.71× |
| ycbcr | reuse | 12 | NumPy | 111.7 | 4756.6 | 42.59× |

A [single-worker recheck](repeat.csv) alternated the order of GoAI
and C++ across ten rounds. Each round timed GoAI for a 300 ms target
and took the median of 51 C++ calls after warm-up. Across rounds the
median was 444.8 µs for GoAI and 531.6 µs for C++ (1.20×).
These ratios apply to this specific compiled loop.

## Verification

The [exhaustive test](../../../../../vision/chroma_test.go) checks
all 16,777,216 byte triples against color.YCbCrToRGB at each of
three horizontal chroma spacings in both output formats. [Crop tests](../../../../../vision/preprocess_parity_test.go)
exercise all six standard chroma layouts, nonzero origins and strided
subimages. [Output tests](../../../../../vision/image_into_test.go)
check caller-owned buffers, guard values, the generic fallback and
short capacities. The driver's exported reference arrays match GoAI
exactly. All four 720p tensor exports and all four resize exports
matched the prior native build byte for byte in both build modes.

| Workers | Native | Pure Go | External comparisons |
|---|---|---|---|
| 1 | [log](yc-p1.txt) | [log](ycpurego-p1.txt) | [CSV](ycext1.csv) |
| 12 | [log](yc-p12.txt) | [log](ycpurego-p12.txt) | [CSV](ycext12.csv) |

## Reproduction

From the repository root with the Python packages above installed,
copy the extended fixture exporter into the disposable prior checkout.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" 50c1b5ff0
cp vision/preprocess_bench_test.go "$tmp/prior/vision/"
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./vision -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./vision -o "$tmp/new$tag.test"
  for phase in base new; do
    mkdir "$tmp/$phase$tag"
    GOAI_VISION_COMPARE_DIR="$tmp/$phase$tag" "$tmp/$phase$tag.test" \
      -test.run '^TestExportVisionPreprocess$'
    diff -qr "$tmp/base" "$tmp/$phase$tag"
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkVision(Preprocess|Into)$/.*/.*/(tensor|reuse|resize)$' \
        -test.benchmem -test.benchtime 100ms
    done > "$tmp/yc$tag-p$p.txt"
  done
done
git -C "$tmp/prior" restore vision/preprocess_bench_test.go
git worktree remove "$tmp/prior"
clang++ -O3 -mcpu=native -std=c++17 testdata/bench_vision_ycbcr.cpp -o "$tmp/native"
for p in 1 12; do
  python3 testdata/bench_vision_preprocess.py "$tmp/new.test" --workers "$p" \
    --rounds 5 --native "$tmp/native" > "$tmp/ycext$p.csv"
done
python3 testdata/bench_vision_preprocess.py "$tmp/new.test" --native "$tmp/native" \
  --repeat-native --rounds 10 > "$tmp/repeat.csv"
```
