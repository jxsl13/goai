# Reusable bicubic resizing

Apple M2 Pro, Go 1.27.5 darwin/arm64, Pillow 12.2.0. All cases use
the same [decoded image fixtures](../m2-resize-dots-20270102/README.md)
and 224×224 packed RGB output as the prior comparison. The resizer
keeps one filter plan for the latest size pair and grayscale or color
mode. It also retains the intermediate image, worker buffers and, for
generic images, a packed source buffer. Reassign the zero value to
release that storage. Use a separate resizer for concurrent calls.

## Paired timings

The [benchmarks](../../../../../vision/resize_workspace_test.go)
use three interleaved 100 ms samples per build. Times are median
microseconds per image, excluding fixture construction.

- Prior measures ResizeRGB at c82ee78e4. New measures the same API.
- First starts with a zero-value RGBResizer and nil output each time.
- Reuse warms the resizer and destination once before timing.
  Every timed call still reads and filters all the source pixels.
- Ratios divide prior by new or prior by reuse. Pure compares prior
  with reuse on purego builds. All other columns use native ARM64.
- Allocation traffic is bytes per call. Reuse excludes the retained
  buffers and measures only new heap allocations after warm-up.

| Case | Format | Workers | Prior | New | First | Reuse | Prior / new | Prior / reuse | Pure | Prior B/op | Reuse B/op |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| up | nrgba | 1 | 158.5 | 158.2 | 159.5 | 137.0 | 1.00× | 1.16× | 1.05× | 247744 | 0 |
| up | nrgba | 12 | 159.7 | 157.5 | 159.6 | 135.3 | 1.01× | 1.18× | 1.11× | 247779 | 16 |
| up | rgba | 1 | 162.5 | 161.5 | 163.1 | 140.8 | 1.01× | 1.15× | 1.05× | 247744 | 0 |
| up | rgba | 12 | 162.5 | 160.7 | 163.0 | 140.8 | 1.01× | 1.15× | 1.08× | 247762 | 16 |
| up | gray | 1 | 113.5 | 86.3 | 90.4 | 68.0 | 1.31× | 1.67× | 1.14× | 204192 | 0 |
| up | gray | 12 | 111.6 | 92.2 | 94.6 | 70.7 | 1.21× | 1.58× | 1.16× | 206679 | 16 |
| up | ycbcr | 1 | 166.0 | 164.8 | 166.6 | 144.4 | 1.01× | 1.15× | 1.05× | 248128 | 0 |
| up | ycbcr | 12 | 165.6 | 164.1 | 166.8 | 144.6 | 1.01× | 1.15× | 1.08× | 248145 | 16 |
| near | nrgba | 1 | 377.8 | 378.2 | 379.6 | 349.4 | 1.00× | 1.08× | 1.04× | 354240 | 0 |
| near | nrgba | 12 | 162.1 | 164.4 | 170.4 | 121.2 | 0.99× | 1.34× | 1.23× | 354291 | 32 |
| near | rgba | 1 | 392.2 | 396.8 | 402.3 | 370.6 | 0.99× | 1.06× | 1.04× | 354240 | 0 |
| near | rgba | 12 | 166.7 | 170.1 | 171.6 | 124.3 | 0.98× | 1.34× | 1.25× | 354279 | 32 |
| near | gray | 1 | 225.1 | 199.1 | 198.5 | 176.1 | 1.13× | 1.28× | 1.08× | 239776 | 0 |
| near | gray | 12 | 130.7 | 117.3 | 117.8 | 79.0 | 1.11× | 1.65× | 1.33× | 242274 | 32 |
| near | ycbcr | 1 | 402.3 | 405.6 | 405.4 | 374.3 | 0.99× | 1.07× | 1.02× | 355008 | 0 |
| near | ycbcr | 12 | 171.2 | 174.1 | 176.2 | 134.0 | 0.98× | 1.28× | 1.26× | 363492 | 32 |
| twice | nrgba | 1 | 689.5 | 691.8 | 693.5 | 643.1 | 1.00× | 1.07× | 1.01× | 498176 | 0 |
| twice | nrgba | 12 | 251.0 | 248.7 | 300.8 | 173.2 | 1.01× | 1.45× | 1.28× | 498218 | 32 |
| twice | rgba | 1 | 751.9 | 759.9 | 757.3 | 706.7 | 0.99× | 1.06× | 1.02× | 498176 | 0 |
| twice | rgba | 12 | 265.7 | 261.5 | 272.8 | 199.8 | 1.02× | 1.33× | 1.25× | 498217 | 32 |
| twice | gray | 1 | 235.9 | 210.3 | 209.3 | 176.2 | 1.12× | 1.34× | 1.05× | 301792 | 0 |
| twice | gray | 12 | 149.8 | 134.3 | 137.6 | 84.1 | 1.12× | 1.78× | 1.31× | 304290 | 32 |
| twice | ycbcr | 1 | 739.3 | 743.4 | 739.4 | 695.5 | 0.99× | 1.06× | 1.01× | 499584 | 0 |
| twice | ycbcr | 12 | 263.1 | 262.3 | 282.4 | 199.9 | 1.00× | 1.32× | 1.26× | 515111 | 32 |
| third | nrgba | 1 | 1173.0 | 1171.1 | 1171.5 | 1108.6 | 1.00× | 1.06× | 1.02× | 657984 | 0 |
| third | nrgba | 12 | 370.1 | 366.2 | 369.2 | 265.5 | 1.01× | 1.39× | 1.26× | 658024 | 32 |
| third | rgba | 1 | 1313.7 | 1304.6 | 1306.0 | 1252.9 | 1.01× | 1.05× | 1.00× | 657984 | 0 |
| third | rgba | 12 | 390.7 | 390.0 | 394.8 | 289.0 | 1.00× | 1.35× | 1.25× | 658024 | 32 |
| third | gray | 1 | 393.4 | 371.0 | 369.7 | 327.5 | 1.06× | 1.20× | 1.03× | 355104 | 0 |
| third | gray | 12 | 192.5 | 183.9 | 184.9 | 119.7 | 1.05× | 1.61× | 1.28× | 357605 | 32 |
| third | ycbcr | 1 | 1280.6 | 1285.1 | 1281.7 | 1213.4 | 1.00× | 1.06× | 1.00× | 660032 | 0 |
| third | ycbcr | 12 | 400.8 | 421.9 | 429.2 | 288.4 | 0.95× | 1.39× | 1.26× | 682604 | 32 |
| hd | nrgba | 1 | 1381.7 | 1382.2 | 1390.5 | 1320.5 | 1.00× | 1.05× | 1.01× | 698256 | 0 |
| hd | nrgba | 12 | 397.7 | 399.1 | 408.3 | 299.1 | 1.00× | 1.33× | 1.15× | 698290 | 32 |
| hd | rgba | 1 | 1653.9 | 1661.5 | 1656.9 | 1584.8 | 1.00× | 1.04× | 1.00× | 698256 | 0 |
| hd | rgba | 12 | 445.5 | 446.7 | 459.0 | 350.1 | 1.00× | 1.27× | 1.11× | 698291 | 32 |
| hd | gray | 1 | 502.9 | 482.2 | 480.9 | 420.2 | 1.04× | 1.20× | 1.03× | 370800 | 0 |
| hd | gray | 12 | 229.5 | 216.1 | 229.8 | 141.1 | 1.06× | 1.63× | 1.25× | 373300 | 32 |
| hd | ycbcr | 1 | 1625.2 | 1630.7 | 1629.3 | 1544.5 | 1.00× | 1.05× | 1.00× | 702352 | 0 |
| hd | ycbcr | 12 | 472.9 | 486.7 | 497.2 | 339.8 | 0.97× | 1.39× | 1.19× | 747446 | 32 |
| full | nrgba | 1 | 2291.9 | 2280.0 | 2279.6 | 2182.4 | 1.01× | 1.05× | 1.01× | 961312 | 0 |
| full | nrgba | 12 | 562.1 | 565.5 | 608.0 | 450.7 | 0.99× | 1.25× | 1.08× | 961344 | 32 |
| full | rgba | 1 | 2897.6 | 2896.7 | 2902.5 | 2795.2 | 1.00× | 1.04× | 1.00× | 961312 | 0 |
| full | rgba | 12 | 662.5 | 665.8 | 675.6 | 520.4 | 1.00× | 1.27× | 1.08× | 961345 | 32 |
| full | gray | 1 | 941.5 | 958.3 | 913.8 | 834.4 | 0.98× | 1.13× | 1.02× | 478208 | 0 |
| full | gray | 12 | 338.5 | 317.3 | 337.6 | 227.1 | 1.07× | 1.49× | 1.21× | 480707 | 32 |
| full | ycbcr | 1 | 2816.2 | 2959.9 | 2840.2 | 2753.8 | 0.95× | 1.02× | 0.99× | 967456 | 0 |
| full | ycbcr | 12 | 689.1 | 712.8 | 720.1 | 539.2 | 0.97× | 1.28× | 1.07× | 1035074 | 32 |
| ultra | nrgba | 1 | 5482.9 | 5707.6 | 5441.5 | 5249.5 | 0.96× | 1.04× | 1.00× | 1737952 | 0 |
| ultra | nrgba | 12 | 1079.1 | 1075.5 | 1183.2 | 994.9 | 1.00× | 1.08× | 1.04× | 1737984 | 32 |
| ultra | rgba | 1 | 7937.9 | 7964.0 | 7948.8 | 7698.9 | 1.00× | 1.03× | 1.00× | 1737952 | 0 |
| ultra | rgba | 12 | 1437.7 | 1432.2 | 1621.1 | 1430.3 | 1.00× | 1.01× | 1.05× | 1737984 | 32 |
| ultra | gray | 1 | 2667.5 | 2646.9 | 2642.4 | 2500.8 | 1.01× | 1.07× | 1.00× | 771520 | 0 |
| ultra | gray | 12 | 638.7 | 619.1 | 645.0 | 503.3 | 1.03× | 1.27× | 1.09× | 774016 | 32 |
| ultra | ycbcr | 1 | 7561.6 | 7559.5 | 7546.7 | 7329.5 | 1.00× | 1.03× | 1.01× | 1750240 | 0 |
| ultra | ycbcr | 12 | 1374.5 | 1414.8 | 1582.0 | 1371.7 | 0.97× | 1.00× | 1.03× | 1885440 | 32 |

## Pillow comparison

The [driver](../../../../../testdata/bench_resize_scale.py) measures
GoAI again with five 120 ms samples using a warm resizer and caller
output. Pillow allocates a resized image and exports packed bytes
on each of five timed calls after warm-up. It converts RGBA or NRGBA
to RGB before resizing. The separate RGB ratio columns exclude that
conversion. Pillow receives preconverted RGB for YCbCr while GoAI
includes color conversion. Gray is expanded after resizing.

Times are median microseconds. The worker limit applies to GoAI.
Ratios divide Pillow time by GoAI time. These numbers include the
different output storage and setup costs of the two APIs.

| Case | Format | Go 1 | Pillow | Ratio | RGB ratio | Go 12 | Pillow | Ratio | RGB ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| up | nrgba | 140.7 | 309.0 | 2.20× | 2.17× | 137.2 | 308.6 | 2.25× | 2.23× |
| up | rgba | 144.5 | 309.0 | 2.14× | 2.12× | 141.6 | 308.5 | 2.18× | 2.16× |
| up | gray | 68.6 | 179.1 | 2.61× | — | 76.5 | 180.5 | 2.36× | — |
| up | ycbcr | 147.7 | 306.2 | 2.07× | — | 144.4 | 305.3 | 2.11× | — |
| near | nrgba | 358.8 | 521.1 | 1.45× | 1.42× | 121.2 | 519.1 | 4.28× | 4.20× |
| near | rgba | 376.2 | 528.5 | 1.40× | 1.38× | 123.6 | 519.4 | 4.20× | 4.12× |
| near | gray | 180.1 | 291.5 | 1.62× | — | 81.4 | 289.9 | 3.56× | — |
| near | ycbcr | 384.6 | 512.1 | 1.33× | — | 130.7 | 512.7 | 3.92× | — |
| twice | nrgba | 662.1 | 1193.3 | 1.80× | 1.78× | 187.1 | 1196.0 | 6.39× | 6.27× |
| twice | rgba | 726.3 | 1195.9 | 1.65× | 1.61× | 194.6 | 1193.2 | 6.13× | 6.03× |
| twice | gray | 181.0 | 395.7 | 2.19× | — | 84.2 | 396.0 | 4.71× | — |
| twice | ycbcr | 721.9 | 1173.2 | 1.63× | — | 182.0 | 1173.6 | 6.45× | — |
| third | nrgba | 1176.0 | 2364.4 | 2.01× | 1.97× | 259.9 | 2361.3 | 9.09× | 8.91× |
| third | rgba | 1373.3 | 2358.2 | 1.72× | 1.68× | 285.7 | 2358.5 | 8.26× | 8.10× |
| third | gray | 348.9 | 758.0 | 2.17× | — | 119.2 | 755.1 | 6.34× | — |
| third | ycbcr | 1308.5 | 2309.9 | 1.77× | — | 279.6 | 2312.7 | 8.27× | — |
| hd | nrgba | 1402.6 | 4208.9 | 3.00× | 2.93× | 297.1 | 4218.4 | 14.20× | 13.88× |
| hd | rgba | 1628.6 | 4212.9 | 2.59× | 2.53× | 344.8 | 4211.0 | 12.21× | 11.97× |
| hd | gray | 431.9 | 991.4 | 2.30× | — | 129.1 | 989.1 | 7.66× | — |
| hd | ycbcr | 1587.6 | 4112.2 | 2.59× | — | 339.4 | 4126.0 | 12.16× | — |
| full | nrgba | 2240.9 | 9009.8 | 4.02× | 3.92× | 451.2 | 9025.0 | 20.00× | 19.58× |
| full | rgba | 2871.6 | 8990.4 | 3.13× | 3.06× | 508.5 | 9025.5 | 17.75× | 17.30× |
| full | gray | 858.6 | 1343.0 | 1.56× | — | 217.2 | 1344.4 | 6.19× | — |
| full | ycbcr | 2776.2 | 8790.5 | 3.17× | — | 501.0 | 8802.3 | 17.57× | — |
| ultra | nrgba | 5443.4 | 34454.1 | 6.33× | 6.09× | 881.9 | 34516.1 | 39.14× | 37.61× |
| ultra | rgba | 7893.5 | 34502.3 | 4.37× | 4.20× | 1330.3 | 34467.6 | 25.91× | 24.95× |
| ultra | gray | 2565.2 | 3522.8 | 1.37× | — | 488.4 | 3527.2 | 7.22× | — |
| ultra | ycbcr | 7521.2 | 33105.3 | 4.40× | — | 1258.9 | 33116.1 | 26.30× | — |

## Equal dimensions

With 224×224 input and output there is no spatial filtering. This
control measures the ordinary ResizeRGB API, including allocation.
The ARM64 path interleaves grayscale channels and drops unused alpha
in groups of sixteen pixels. Grayscale now writes directly to output
when neither axis changes. Times are median microseconds from three
interleaved 200 ms samples. Ratios divide prior by new time.

| Format | Workers | Prior | New | Ratio |
|---|---:|---:|---:|---:|
| rgba | 1 | 109.4 | 28.6 | 3.83× |
| gray | 1 | 42.7 | 11.3 | 3.78× |
| nrgba | 1 | 92.4 | 13.3 | 6.93× |
| ycbcr | 1 | 24.0 | 23.6 | 1.02× |
| rgba | 12 | 56.9 | 28.0 | 2.03× |
| gray | 12 | 52.1 | 17.5 | 2.98× |
| nrgba | 12 | 53.2 | 19.6 | 2.72× |
| ycbcr | 12 | 25.5 | 25.8 | 0.99× |

## Findings

After warm-up, all 28 cases recorded zero heap allocations with one
worker in both native and purego builds. Median allocation traffic at
twelve workers was 16 or 32 bytes per call. For 4K YCbCr at twelve
workers this fell from 1,885,440 bytes to 32 bytes. Time in that
paired run was essentially unchanged, and the first call cost
1.58 ms compared with 1.37 ms for prior ResizeRGB. The largest
relative improvements came on smaller inputs and grayscale. Some
ordinary calls were slower, including the 1080p single-worker YCbCr
case at 2.96 ms compared with 2.82 ms before.

The separate Pillow comparison used preallocated Go output and
reported 39.14× for 4K NRGBA at twelve Go workers. Excluding Pillow's
input conversion gave 37.61×. At one Go worker these ratios were
6.33× and 6.09×. These results depend on the input format, worker
count and available memory bandwidth.

## Verification

The native and purego versions of ResizeRGB matched the prior native
build byte for byte on all 28 cases. The export test passes each input
through one shared resizer twice, filling the destination with the
complement of the expected output before each call. Every byte must
match ResizeRGB, and every timed Pillow result must also match.
The [unit tests](../../../../../vision/resize_workspace_test.go)
cover changed sizes, channel counts, nonopaque RGBA, source mutation,
nonstandard images, short destinations, output ownership and guards.
The [job test](../../../../../vision/resize_kernel_test.go) checks
that no input or output slice remains in the reusable job.

| Workers | Native | Pure Go | Pillow | Equal dimensions |
|---|---|---|---|---|
| 1 | [log](rw-p1.txt) | [log](rwpurego-p1.txt) | [CSV](rwext1.csv) | [log](rwsame1.txt) |
| 12 | [log](rw-p12.txt) | [log](rwpurego-p12.txt) | [CSV](rwext12.csv) | [log](rwsame12.txt) |

## Reproduction

Run at the repository root with Pillow installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" c82ee78e4
for tag in '' purego; do
  (cd "$tmp/prior" && go test -tags="$tag" -c ./vision -o "$tmp/base$tag.test")
  go test -tags="$tag" -c ./vision -o "$tmp/new$tag.test"
  for phase in base new; do
    mkdir "$tmp/$phase$tag"
    GOAI_SCALE_DIR="$tmp/$phase$tag" "$tmp/$phase$tag.test" -test.run '^TestExportResizeScale$'
    diff -qr "$tmp/base" "$tmp/$phase$tag"
  done
  for p in 1 12; do
    for phase in base new new base base new; do
      echo "$phase"
      GOMAXPROCS=$p "$tmp/$phase$tag.test" -test.run '^$' \
        -test.bench '^BenchmarkResize(Scale|Workspace)$' -test.benchmem -test.benchtime 100ms
    done > "$tmp/rw$tag-p$p.txt"
  done
done
git worktree remove "$tmp/prior"
for p in 1 12; do
  python3 testdata/bench_resize_scale.py "$tmp/new.test" --workers "$p" \
    --reuse --rounds 5 > "$tmp/rwext$p.csv"
  for phase in base new new base base new; do
    echo "$phase"
    GOMAXPROCS=$p "$tmp/$phase.test" -test.run '^$' \
      -test.bench '^BenchmarkVisionPreprocess$/.*/224x224/resize$' \
      -test.benchmem -test.benchtime 200ms
  done > "$tmp/rwsame$p.txt"
done
```
