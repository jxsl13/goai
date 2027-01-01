# Single-feature K-means

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0 and
NumPy 2.5.1. The [fixtures](../../../../../classic/lloyd_workload_test.go)
use float64 Gaussian observations around seeded centers. OrderedTail
sorts the observations following the initial centers. All implementations
start from the first k samples and use the same iteration limit.

## Assignment and centroid updates

For adjacent sorted centers a < b, the difference between their scores
at x is 2(b−a)((a+b)/2−x). Outside a rounding allowance on either side
of the midpoint the nearer center also beats every more distant center
on that side. Binary searches locate the certified intervals. For all
remaining observations, full scoring in center ID order resolves ties
and cancellation. Coincident centers retain the first ID.

The input permutation stays fixed across iterations. The solver
updates only the newly covered ends of each certified interval.
Centroid sums always visit the original input order. For nearly ordered
input consecutive runs of the same label share an accumulator.
Two centers use a direct scoring pass. The original implementation
still handles small datasets, nonfinite or extreme coordinates, and
short runs of one or two steps with three through 96 centers.

## Paired Go results

The table reports median fit times in milliseconds and allocated bytes
per fit over three interleaved samples per build with 120 ms targets.
Ratios divide the median at f52691916 by the updated median. Input
generation and export are untimed. Logs cover [native one](ll-1.txt),
[native twelve](ll-12.txt), [portable one](llpurego-1.txt) and
[portable twelve](llpurego-12.txt).

All twelve input, center and label exports matched byte for byte
across revisions, worker limits and build tags. Native single-worker
quantize fell from 44.41 to 0.60 ms and from 4.41 MB to 109 KB per fit.
The oneStep control retains the old path. An index and a value per
observation replace the score matrix for large center counts. On many
the updated native single-worker fit used 200 extra bytes.

| Case | Build | Workers | Before ms | After ms | Ratio | Before bytes | After bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| pair | native | 1 | 0.187 | 0.123 | 1.53× | 98808 | 65600 |
| three | native | 1 | 0.872 | 0.522 | 1.67× | 197184 | 196856 |
| converged | native | 1 | 14.220 | 1.858 | 7.65× | 199352 | 199296 |
| quantize | native | 1 | 44.414 | 0.600 | 74.05× | 4406114 | 108672 |
| few | native | 1 | 0.551 | 0.305 | 1.81× | 197344 | 197016 |
| bins | native | 1 | 5.194 | 0.979 | 5.31× | 198072 | 197888 |
| many | native | 1 | 23.951 | 2.015 | 11.89× | 398392 | 398592 |
| palette | native | 1 | 102.153 | 1.569 | 65.11× | 17126820 | 403584 |
| low | native | 1 | 0.980 | 0.121 | 8.07× | 27320 | 27264 |
| partial | native | 1 | 0.778 | 0.263 | 2.96× | 199352 | 199296 |
| oneStep | native | 1 | 0.178 | 0.177 | 1.00× | 199352 | 199352 |
| orderedTail | native | 1 | 9.292 | 1.007 | 9.23× | 199352 | 199296 |
| pair | native | 12 | 0.187 | 0.119 | 1.57× | 98815 | 65600 |
| three | native | 12 | 0.864 | 0.522 | 1.66× | 197215 | 196875 |
| converged | native | 12 | 10.916 | 1.854 | 5.89× | 202748 | 199296 |
| quantize | native | 12 | 33.835 | 0.603 | 56.11× | 4427076 | 108672 |
| few | native | 12 | 0.539 | 0.296 | 1.82× | 197345 | 197016 |
| bins | native | 12 | 5.324 | 0.990 | 5.38× | 199677 | 197888 |
| many | native | 12 | 10.066 | 2.014 | 5.00× | 400426 | 398592 |
| palette | native | 12 | 61.959 | 1.537 | 40.31× | 17148780 | 403584 |
| low | native | 12 | 0.975 | 0.127 | 7.67× | 27320 | 27264 |
| partial | native | 12 | 0.455 | 0.256 | 1.78× | 199435 | 199296 |
| oneStep | native | 12 | 0.110 | 0.110 | 1.00× | 199370 | 199376 |
| orderedTail | native | 12 | 7.592 | 1.024 | 7.41× | 200953 | 199296 |
| pair | purego | 1 | 0.336 | 0.121 | 2.77× | 135384 | 65600 |
| three | purego | 1 | 2.141 | 0.518 | 4.13× | 336600 | 196856 |
| converged | purego | 1 | 21.647 | 1.846 | 11.72× | 199096 | 199296 |
| quantize | purego | 1 | 88.870 | 0.595 | 149.45× | 4406252 | 108672 |
| few | purego | 1 | 0.622 | 0.302 | 2.06× | 197280 | 197016 |
| bins | purego | 1 | 6.618 | 0.978 | 6.77× | 197944 | 197888 |
| many | purego | 1 | 50.632 | 2.015 | 25.13× | 397882 | 398592 |
| palette | purego | 1 | 203.677 | 1.557 | 130.85× | 17127320 | 403584 |
| low | purego | 1 | 1.562 | 0.117 | 13.36× | 27064 | 27264 |
| partial | purego | 1 | 1.500 | 0.255 | 5.88× | 199096 | 199296 |
| oneStep | purego | 1 | 0.343 | 0.343 | 1.00× | 199096 | 199096 |
| orderedTail | purego | 1 | 14.726 | 1.016 | 14.49× | 199096 | 199296 |
| pair | purego | 12 | 0.330 | 0.118 | 2.81× | 135398 | 65600 |
| three | purego | 12 | 1.838 | 0.505 | 3.64× | 339925 | 196875 |
| converged | purego | 12 | 14.152 | 1.835 | 7.71× | 202492 | 199296 |
| quantize | purego | 12 | 41.673 | 0.597 | 69.80× | 4433986 | 108672 |
| few | purego | 12 | 0.618 | 0.292 | 2.11× | 197280 | 197016 |
| bins | purego | 12 | 6.285 | 0.971 | 6.48× | 199550 | 197888 |
| many | purego | 12 | 15.189 | 1.984 | 7.66× | 400155 | 398592 |
| palette | purego | 12 | 74.638 | 1.529 | 48.81× | 17138792 | 403584 |
| low | purego | 12 | 1.564 | 0.117 | 13.33× | 27064 | 27264 |
| partial | purego | 12 | 0.655 | 0.245 | 2.67× | 199179 | 199296 |
| oneStep | purego | 12 | 0.157 | 0.156 | 1.01× | 199116 | 199122 |
| orderedTail | purego | 12 | 9.304 | 0.984 | 9.45× | 200697 | 199296 |

## External comparison

The [one-worker](ll-1.csv) and [twelve-worker](ll-12.csv) runs measure
three samples per implementation. The ratio divides the faster
scikit-learn median by GoAI time. The interval solver runs serially.
Thread overhead can affect these short fits. Iterations show the
scikit-learn Lloyd count and the configured cap.

The driver checks centers against both external solvers and against
the means of the returned clusters. GoAI returns the labels used to
compute its last centers. Scikit-learn reassigns to the final centers
after hitting the cap, so capped runs can return different labels
and inertia. The last column gives the maximum differing label count
against either solver. Use converged runs for equivalent work.

All six converged cases agreed on every label. At one worker GoAI
was 3.90× to 61.30× faster than the faster external solver on these
cases. The capped oneStep control had the largest discrepancy with
1042 different labels and 22.1% relative inertia difference.

| Case | Workers | GoAI ms | Lloyd ms | Elkan ms | Ratio | Iterations | Different labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| bins | 1 | 0.973 | 16.606 | 20.131 | 17.07× | 100/100 | 3 |
| converged | 1 | 1.852 | 65.805 | 52.935 | 28.58× | 212/1000 | 0 |
| few | 1 | 0.303 | 1.730 | 2.636 | 5.71× | 15/100 | 0 |
| low | 1 | 0.117 | 4.749 | 7.022 | 40.47× | 83/100 | 0 |
| many | 1 | 2.012 | 128.143 | 65.554 | 32.58× | 100/100 | 16 |
| oneStep | 1 | 0.176 | 1.133 | 1.809 | 6.45× | 1/1 | 1042 |
| orderedTail | 1 | 0.981 | 31.906 | 21.794 | 22.22× | 100/100 | 70 |
| pair | 1 | 0.121 | 0.744 | 1.256 | 6.14× | 10/100 | 0 |
| palette | 1 | 1.555 | 153.744 | 74.074 | 47.65× | 50/50 | 117 |
| partial | 1 | 0.259 | 2.383 | 3.138 | 9.21× | 5/5 | 445 |
| quantize | 1 | 0.598 | 67.235 | 36.681 | 61.30× | 88/1000 | 0 |
| three | 1 | 0.516 | 2.010 | 3.154 | 3.90× | 23/100 | 0 |
| bins | 12 | 0.974 | 33.609 | 46.858 | 34.49× | 100/100 | 3 |
| converged | 12 | 1.840 | 73.152 | 140.112 | 39.75× | 212/1000 | 0 |
| few | 12 | 0.291 | 5.291 | 6.917 | 18.18× | 15/100 | 0 |
| low | 12 | 0.123 | 8.579 | 14.227 | 69.52× | 83/100 | 0 |
| many | 12 | 1.994 | 52.595 | 81.138 | 26.37× | 100/100 | 16 |
| oneStep | 12 | 0.109 | 1.259 | 1.720 | 11.50× | 1/1 | 1042 |
| orderedTail | 12 | 0.973 | 35.642 | 63.383 | 36.62× | 100/100 | 70 |
| pair | 12 | 0.117 | 3.679 | 4.752 | 31.36× | 10/100 | 0 |
| palette | 12 | 1.534 | 39.189 | 132.921 | 25.54× | 50/50 | 117 |
| partial | 12 | 0.250 | 2.881 | 4.168 | 11.51× | 5/5 | 445 |
| quantize | 12 | 0.596 | 37.173 | 101.423 | 62.38× | 88/1000 | 0 |
| three | 12 | 0.510 | 7.685 | 10.532 | 15.08× | 23/100 | 0 |

## Reproduction

Run at this revision from the repository root. The overlay selects the
previous KMeans implementation with the same benchmark harness.

```sh
set -e
tmp=$(mktemp -d)
git show f52691916:classic/models.go > "$tmp/base.go"
printf '{"Replace":{"%s/classic/models.go":"%s/base.go"}}' "$PWD" "$tmp" > "$tmp/overlay.json"
for tag in '' purego; do
  go test -tags="$tag" -overlay="$tmp/overlay.json" -c ./classic -o "$tmp/old$tag.test"
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    for v in old new; do
      dir="$tmp/$v$tag-$p"
      mkdir "$dir"
      GOAI_LLOYD_DIR="$dir" GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^TestExportLloydLine$'
      diff -qr "$tmp/old-1" "$dir"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkLloydLine$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/lloyd_compare.py "$tmp/new.test" --line --rounds 3 --workers "$p"
done
```
