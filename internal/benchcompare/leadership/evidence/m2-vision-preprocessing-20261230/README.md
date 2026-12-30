# Vision preprocessing on Apple M2 Pro

Go 1.27.5 darwin/arm64, Python 3.14.7, NumPy 2.5.1 and Pillow 12.2.0.
Fixtures use deterministic random pixels in memory. RGBA is opaque,
NRGBA has varying alpha, Gray is single-channel and YCbCr is 4:2:0.
Image decoding and disk I/O are excluded. The tensor operation produces
three contiguous premultiplied float32 planes at source resolution.
The resize operation produces packed straight RGB bytes at 224×224.
The 224×224 resize fixture measures conversion without interpolation.

The [Go samples](paired.txt) alternate revisions with five 120 ms
benchmark samples each on 12 workers. The baseline uses the same
benchmark file on d850325bb. The later main update before the final
build changed no vision, tensor or parallel worker code.

The [one-worker](compare-1.csv) and [12-worker](compare-12.csv) runs
measure the same 1280×720 inputs against NumPy and Pillow. Each reports
median nanoseconds over five Go benchmark samples and five Python calls
after warm-up. Worker counts set GOMAXPROCS. Python uses library defaults.
NumPy writes a contiguous output and uses a precomputed premultiplication
table for straight alpha. Pillow resizes gray before expanding to RGB.
Exact equality is checked on every Python call. YCbCr is checked against
Go's standard image and color implementations across all six subsampling
layouts in the Go tests.

## Reproduction

Run from the root with the Python dependencies above available.

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" d850325bb
cp vision/preprocess_bench_test.go "$tmp/base/vision/"
(cd "$tmp/base" && go test -c ./vision -o "$tmp/before.test")
rm "$tmp/base/vision/preprocess_bench_test.go"
git worktree remove "$tmp/base"
go test -c ./vision -o "$tmp/after.test"
for phase in before after after before before after after before before after; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkVisionPreprocess$' -test.benchmem -test.benchtime=120ms
done
for workers in 1 12; do
  python3 testdata/bench_vision_preprocess.py "$tmp/after.test" --workers "$workers"
done
```

## Median results

| 1920×1080 operation | Before ms | After ms | Speedup |
| --- | ---: | ---: | ---: |
| RGBA tensor | 23.328 | 0.786 | 29.67× |
| RGBA resize | 43.393 | 2.111 | 20.55× |
| Gray tensor | 9.159 | 0.661 | 13.86× |
| Gray resize | 28.821 | 0.858 | 33.58× |
| NRGBA tensor | 23.363 | 1.170 | 19.96× |
| NRGBA resize | 2.074 | 1.989 | 1.04× |
| YCbCr tensor | 48.670 | 3.531 | 13.78× |
| YCbCr resize | 7.263 | 4.902 | 1.48× |

NRGBA resizing had a direct input path before this change. Its 720p
median rose from 1.025 to 1.042 ms in the paired run.

| 1280×720 operation | GoAI 1 worker ms | Reference ms | GoAI 12 workers ms | Reference ms |
| --- | ---: | ---: | ---: | ---: |
| RGBA tensor | 1.156 | 1.089 | 0.386 | 1.113 |
| RGBA resize | 5.549 | 4.228 | 1.003 | 4.234 |
| Gray tensor | 0.646 | 0.526 | 0.322 | 0.534 |
| Gray resize | 1.827 | 0.999 | 0.479 | 0.993 |
| NRGBA tensor | 2.149 | 12.871 | 0.592 | 12.906 |
| NRGBA resize | 5.150 | 4.231 | 1.065 | 4.240 |

NumPy or Pillow led in five of six one-worker cases. GoAI led in all
six with 12 workers on this machine. The random samples exercise color
conversion and resampling cost without measuring a full image pipeline.
