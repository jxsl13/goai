# Bicubic downsampling with exact byte dot products

Apple M2 Pro, Go 1.27.5 darwin/arm64, Pillow 12.2.0. All cases
resize decoded [deterministic images](../../../../../vision/resize_scale_test.go)
to packed 224×224 RGB. The four formats are opaque RGBA, random
straight-alpha NRGBA, grayscale and 4:2:0 YCbCr. ResizeRGB discards
alpha. Timings include coefficient setup, intermediate storage and
output allocation. Image creation, file I/O and checks are untimed.

| Case | Source |
|---|---|
| up | 128×96 |
| near | 256×256 |
| twice | 448×448 |
| third | 672×672 |
| hd | 1280×720 |
| full | 1920×1080 |
| ultra | 3840×2160 |

## Method

The portable horizontal filter groups four input pixels, with fixed
offsets for one, three and four bytes per pixel. On Darwin ARM64 the
runtime checks FEAT_I8MM before using mixed unsigned and signed dot
products. Color downsampling requires at least 32 source rows and
at least 16 padded coefficients in the middle output column to use
this path. Grayscale keeps its separate vector kernel.

Each fixed-point coefficient is expressed as three signed base-256
digits. Packing reuses the filter's coefficient buffer. Each vector
covers sixteen source pixels, with a final eight-pixel load when
needed. The three sums are combined modulo 2³² before the existing
rounding and clipping. The original filter runs if any coefficient
is outside the representable range. The vertical filter is unchanged.

## Paired Go measurements

Median microseconds over three interleaved samples targeting 120 ms
per build. Ratios divide prior time (fa4ab679e) by new time for the
same build mode and worker limit. The final two ratios use purego.

| Case | Format | Prior 1 | New 1 | Ratio 1 | Prior 12 | New 12 | Ratio 12 | Pure 1 | Pure 12 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| up | nrgba | 215.5 | 169.0 | 1.28× | 200.4 | 165.8 | 1.21× | 1.09× | 1.14× |
| up | rgba | 218.3 | 176.7 | 1.24× | 202.2 | 190.8 | 1.06× | 1.03× | 1.15× |
| up | gray | 143.5 | 126.8 | 1.13× | 135.1 | 142.1 | 0.95× | 1.01× | 1.14× |
| up | ycbcr | 219.5 | 183.5 | 1.20× | 203.6 | 207.1 | 0.98× | 1.01× | 1.12× |
| near | nrgba | 510.8 | 411.2 | 1.24× | 186.2 | 224.2 | 0.83× | 1.06× | 1.07× |
| near | rgba | 503.7 | 431.4 | 1.17× | 184.9 | 205.9 | 0.90× | 1.03× | 1.05× |
| near | gray | 260.2 | 245.9 | 1.06× | 132.6 | 159.8 | 0.83× | 1.04× | 1.02× |
| near | ycbcr | 536.2 | 436.8 | 1.23× | 192.2 | 177.1 | 1.09× | 1.11× | 1.06× |
| twice | nrgba | 762.6 | 755.7 | 1.01× | 269.6 | 256.6 | 1.05× | 1.19× | 1.13× |
| twice | rgba | 821.9 | 824.6 | 1.00× | 281.5 | 268.6 | 1.05× | 1.15× | 1.12× |
| twice | gray | 253.8 | 259.2 | 0.98× | 146.9 | 150.9 | 0.97× | 1.03× | 1.00× |
| twice | ycbcr | 790.8 | 799.1 | 0.99× | 282.0 | 268.3 | 1.05× | 1.16× | 1.11× |
| third | nrgba | 1346.9 | 1286.3 | 1.05× | 384.3 | 370.6 | 1.04× | 1.27× | 1.17× |
| third | rgba | 1491.6 | 1438.3 | 1.04× | 410.3 | 391.6 | 1.05× | 1.24× | 1.14× |
| third | gray | 415.3 | 433.3 | 0.96× | 194.4 | 195.7 | 0.99× | 1.02× | 1.01× |
| third | ycbcr | 1482.1 | 1400.2 | 1.06× | 428.4 | 407.9 | 1.05× | 1.19× | 1.08× |
| hd | nrgba | 1751.9 | 1500.1 | 1.17× | 443.6 | 403.3 | 1.10× | 1.26× | 1.14× |
| hd | rgba | 2046.3 | 1745.9 | 1.17× | 491.4 | 452.6 | 1.09× | 1.26× | 1.13× |
| hd | gray | 534.8 | 542.3 | 0.99× | 234.7 | 236.1 | 0.99× | 1.10× | 1.06× |
| hd | ycbcr | 2019.4 | 1808.6 | 1.12× | 524.7 | 482.4 | 1.09× | 1.18× | 1.13× |
| full | nrgba | 3543.3 | 2441.6 | 1.45× | 688.3 | 570.8 | 1.21× | 1.28× | 1.21× |
| full | rgba | 4232.6 | 3015.9 | 1.40× | 760.6 | 670.6 | 1.13× | 1.27× | 1.19× |
| full | gray | 1032.3 | 1021.5 | 1.01× | 343.7 | 342.8 | 1.00× | 1.15× | 1.10× |
| full | ycbcr | 4124.6 | 3058.1 | 1.35× | 868.8 | 705.7 | 1.23× | 1.18× | 1.13× |
| ultra | nrgba | 10708.8 | 6035.9 | 1.77× | 1618.3 | 1171.6 | 1.38× | 1.38× | 1.23× |
| ultra | rgba | 13270.7 | 8610.3 | 1.54× | 1995.4 | 1607.4 | 1.24× | 1.38× | 1.26× |
| ultra | gray | 2889.3 | 2950.1 | 0.98× | 642.5 | 649.5 | 0.99× | 1.25× | 1.16× |
| ultra | ycbcr | 12839.4 | 8251.6 | 1.56× | 1938.2 | 1533.5 | 1.26× | 1.22× | 1.19× |

## Pillow comparison

The [driver](../../../../../testdata/bench_resize_scale.py) measures GoAI again over
five 120 ms samples and Pillow over five calls after warm-up. It checks
each packed RGB output for exact equality. All times are medians in
microseconds. The worker limit applies to GoAI. Ratios divide Pillow
time by GoAI time. Each worker setting has its own Pillow measurement.

Pillow converts the RGBA and NRGBA inputs to RGB before resizing.
The RGB ratio columns also measure the same resizes with this
conversion done outside the timer. Gray remains single-channel
until the final expansion. YCbCr is supplied to Pillow as preconverted
RGB, while GoAI includes chroma expansion and color conversion.
All Pillow measurements include exporting the packed bytes.

| Case | Format | Go 1 | Pillow | Ratio | RGB ratio | Go 12 | Pillow | Ratio | RGB ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| up | nrgba | 165.0 | 309.0 | 1.87× | 1.85× | 160.6 | 323.5 | 2.01× | 2.04× |
| up | rgba | 168.2 | 308.9 | 1.84× | 1.81× | 165.6 | 323.1 | 1.95× | 1.98× |
| up | gray | 119.3 | 181.0 | 1.52× | — | 112.4 | 186.9 | 1.66× | — |
| up | ycbcr | 169.0 | 305.8 | 1.81× | — | 168.4 | 319.0 | 1.89× | — |
| near | nrgba | 386.5 | 549.6 | 1.42× | 1.38× | 164.9 | 519.3 | 3.15× | 3.09× |
| near | rgba | 403.2 | 545.5 | 1.35× | 1.33× | 169.5 | 519.6 | 3.06× | 3.01× |
| near | gray | 231.8 | 306.9 | 1.32× | — | 132.5 | 293.6 | 2.22× | — |
| near | ycbcr | 413.3 | 536.1 | 1.30× | — | 174.4 | 509.4 | 2.92× | — |
| twice | nrgba | 709.0 | 1255.5 | 1.77× | 1.74× | 256.0 | 1198.2 | 4.68× | 4.57× |
| twice | rgba | 770.1 | 1255.2 | 1.63× | 1.61× | 281.1 | 1212.9 | 4.32× | 4.17× |
| twice | gray | 240.8 | 425.7 | 1.77× | — | 146.6 | 399.3 | 2.72× | — |
| twice | ycbcr | 758.8 | 1264.1 | 1.67× | — | 281.3 | 1183.6 | 4.21× | — |
| third | nrgba | 1206.2 | 2557.5 | 2.12× | 2.04× | 365.6 | 2359.0 | 6.45× | 6.32× |
| third | rgba | 1346.3 | 2555.8 | 1.90× | 1.85× | 394.2 | 2368.2 | 6.01× | 5.86× |
| third | gray | 401.7 | 766.9 | 1.91× | — | 195.8 | 754.5 | 3.85× | — |
| third | ycbcr | 1307.1 | 2441.1 | 1.87× | — | 401.3 | 2309.9 | 5.76× | — |
| hd | nrgba | 1415.2 | 4475.5 | 3.16× | 2.96× | 403.7 | 4212.2 | 10.43× | 10.20× |
| hd | rgba | 1695.9 | 4369.6 | 2.58× | 2.61× | 453.6 | 4212.0 | 9.29× | 9.08× |
| hd | gray | 515.8 | 1055.8 | 2.05× | — | 235.2 | 992.0 | 4.22× | — |
| hd | ycbcr | 1668.6 | 4284.1 | 2.57× | — | 477.5 | 4117.5 | 8.62× | — |
| full | nrgba | 2338.2 | 8998.0 | 3.85× | 3.76× | 580.4 | 9014.3 | 15.53× | 15.26× |
| full | rgba | 2966.8 | 8997.9 | 3.03× | 2.96× | 681.2 | 8996.2 | 13.21× | 12.94× |
| full | gray | 962.3 | 1343.6 | 1.40× | — | 341.2 | 1346.5 | 3.95× | — |
| full | ycbcr | 2888.3 | 8979.9 | 3.11× | — | 715.4 | 8789.5 | 12.29× | — |
| ultra | nrgba | 5565.3 | 36127.5 | 6.49× | 6.28× | 1075.1 | 34500.0 | 32.09× | 30.83× |
| ultra | rgba | 8072.6 | 36192.7 | 4.48× | 4.31× | 1438.1 | 34500.4 | 23.99× | 24.34× |
| ultra | gray | 2720.8 | 3721.3 | 1.37× | — | 654.8 | 3522.8 | 5.38× | — |
| ultra | ycbcr | 7758.7 | 34556.1 | 4.45× | — | 1378.9 | 34815.6 | 25.25× | — |

## Small-image recheck

The 256×256 twelve-worker results varied between runs. The
[longer check](rfrecheck.txt) reverses the initial order and takes
four 350 ms samples per build. The larger slowdowns for near NRGBA
and grayscale did not repeat. Near YCbCr took about 4% longer in
the repeat. The two small cases use the portable horizontal filter.

| Case | Format | Prior 12 µs | New 12 µs | Ratio |
|---|---|---:|---:|---:|
| up | nrgba | 213.4 | 163.5 | 1.31× |
| up | rgba | 207.7 | 172.9 | 1.20× |
| up | gray | 135.6 | 113.7 | 1.19× |
| up | ycbcr | 208.7 | 182.8 | 1.14× |
| near | nrgba | 190.3 | 179.6 | 1.06× |
| near | rgba | 193.6 | 183.8 | 1.05× |
| near | gray | 134.7 | 134.0 | 1.00× |
| near | ycbcr | 198.4 | 206.2 | 0.96× |

## Verification

The native and purego outputs matched the prior native build byte
for byte across all 28 cases. The [filter tests](../../../../../vision/resize_kernel_test.go)
check both pixel strides, grayscale, odd widths, upsampling,
bilinear and bicubic coefficients and guard bytes against an independent
int64 sum. The [packing tests](../../../../../vision/resize_dot_darwin_arm64_test.go)
check signed digit boundaries, tail groups and fallback without
partial mutation. The M2 Pro runtime reported FEAT_I8MM enabled.

| Workers | Native | Pure Go | Pillow |
|---|---|---|---|
| 1 | [log](rf-p1.txt) | [log](rfpurego-p1.txt) | [CSV](rfext1.csv) |
| 12 | [log](rf-p12.txt) | [log](rfpurego-p12.txt) | [CSV](rfext12.csv) |

## Reproduction

Run at the repository root with Pillow installed. Copy only the
new benchmark and export fixtures to the disposable prior checkout.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/prior" fa4ab679e
cp vision/resize_scale_test.go "$tmp/prior/vision/"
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
        -test.bench '^BenchmarkResizeScale$' -test.benchmem -test.benchtime 120ms
    done > "$tmp/rf$tag-p$p.txt"
  done
done
rm "$tmp/prior/vision/resize_scale_test.go"
git worktree remove "$tmp/prior"
for p in 1 12; do
  python3 testdata/bench_resize_scale.py "$tmp/new.test" --workers "$p" \
    --rounds 5 > "$tmp/rfext$p.csv"
done
for phase in new base base new new base base new; do
  echo "$phase"
  GOMAXPROCS=12 "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkResizeScale$/(near|up)/' \
    -test.benchtime 350ms -test.benchmem
done > "$tmp/rfrecheck.txt"
```
