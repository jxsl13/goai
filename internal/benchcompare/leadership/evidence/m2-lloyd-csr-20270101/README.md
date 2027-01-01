# Real-valued sparse K-means

Apple M2 Pro, Go 1.27.5 darwin/arm64, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All cases start from the first k rows and
use a single initialization. Times include validation and center
copies. The [example](../../../../../classic/example_test.go) shows
the compressed sparse row API.

## Algorithm

KMeansCSR keeps the sparse features in input order. For sufficiently
sparse dense input, KMeans can build the same representation after
checking every row. The automatic path requires at least 256 samples,
96 to 4096 features, at most 32 nonzeros per row, occupancy at most
one eighth overall and more than one iteration. Sampling can reject
the path early. Binary inputs can still use the existing bit packing.

The score kernel handles adjacent centers together. ARM64 loads a
single multiplier for eight or sixteen centers, retaining feature
order within every dot product. The nearest and second nearest
scores feed the same movement bounds as dense K-means. When a point
moves, both affected centers are recomputed by adding observations
in original order. Empty clusters keep their previous centers.

## Paired Go measurements

The [fixtures](../../../../../classic/lloyd_workload_test.go) use seed
(1234, 17). Each real-valued sparse sample after initialization has
a perturbed class coordinate, an additional Gaussian contribution at
a random class coordinate, and six draws for background coordinates.
Indices can repeat. Flags is binary and control is dense. Partial
stops after three iterations.

The table reports median milliseconds and allocated bytes per fit
from three interleaved samples with 120 ms targets. Speedups compare
the existing dense input API at f89d79144 and this revision. CSR
times exclude conversion. Logs cover [native one](lc-1.txt),
[native twelve](lc-12.txt), [portable one](lcpurego-1.txt) and
[portable twelve](lcpurego-12.txt). Warm allocation counts exclude
retained pool storage. A pooled conversion buffer can hold up to
65536 offsets and 65536 index-value pairs. Center storage still
scales with the number of centers times the feature count.

All ten exports matched the baseline byte for byte in each build
and worker configuration, including both Go input formats. At one
native worker the 2048-feature fit fell from 53.08 to 2.45 ms, with
allocation traffic falling from 40.04 MB to 1.65 MB. The 128-feature
medium fit improved 1.87× but allocated about 45 KB more. The portable
one-worker narrow control was 7% slower.

| Case | Build | Workers | Prior ms | New ms | Ratio | CSR ms | Prior bytes | New bytes | CSR bytes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| narrow | native | 1 | 1.761 | 1.774 | 0.99× | 1.587 | 110753 | 110753 | 143976 |
| medium | native | 1 | 3.504 | 1.875 | 1.87× | 1.293 | 148529 | 193382 | 181761 |
| odd | native | 1 | 11.037 | 2.187 | 5.05× | 1.490 | 9065591 | 226589 | 213072 |
| wide | native | 1 | 17.965 | 2.099 | 8.56× | 1.237 | 18202459 | 342244 | 329217 |
| vocabulary | native | 1 | 53.080 | 2.446 | 21.70× | 1.667 | 40043621 | 1648359 | 1640849 |
| many | native | 1 | 105.862 | 9.749 | 10.86× | 9.482 | 14075360 | 708111 | 708066 |
| partial | native | 1 | 9.283 | 1.298 | 7.15× | 0.528 | 13291212 | 271139 | 262544 |
| separated | native | 1 | 1.927 | 0.950 | 2.03× | 0.227 | 9112593 | 230904 | 230913 |
| flags | native | 1 | 1.151 | 1.153 | 1.00× | 1.372 | 386584 | 386568 | 181761 |
| control | native | 1 | 0.915 | 0.930 | 0.98× | 1.172 | 74417 | 74417 | 123649 |
| narrow | native | 12 | 1.342 | 1.339 | 1.00× | 1.408 | 144419 | 144243 | 144245 |
| medium | native | 12 | 1.806 | 1.272 | 1.42× | 1.061 | 182099 | 356726 | 182010 |
| odd | native | 12 | 5.361 | 1.459 | 3.67× | 1.245 | 9088688 | 326576 | 213281 |
| wide | native | 12 | 7.919 | 1.326 | 5.97× | 1.065 | 18323152 | 461063 | 329393 |
| vocabulary | native | 12 | 19.231 | 2.282 | 8.43× | 1.807 | 41144633 | 1756524 | 1640994 |
| many | native | 12 | 28.762 | 4.268 | 6.74× | 4.193 | 15008766 | 926787 | 746155 |
| partial | native | 12 | 2.941 | 0.647 | 4.55× | 0.414 | 13323268 | 341245 | 262609 |
| separated | native | 12 | 1.057 | 0.404 | 2.61× | 0.212 | 9151924 | 305790 | 230961 |
| flags | native | 12 | 0.813 | 0.824 | 0.99× | 1.112 | 386801 | 386787 | 181961 |
| control | native | 12 | 0.691 | 0.690 | 1.00× | 0.974 | 91233 | 91232 | 140465 |
| narrow | purego | 1 | 3.625 | 3.877 | 0.93× | 1.801 | 106657 | 106657 | 143976 |
| medium | purego | 1 | 7.514 | 2.626 | 2.86× | 1.767 | 5005938 | 197691 | 181761 |
| odd | purego | 1 | 13.818 | 2.952 | 4.68× | 1.929 | 9066102 | 230819 | 213072 |
| wide | purego | 1 | 24.577 | 2.978 | 8.25× | 1.668 | 18206209 | 347914 | 329217 |
| vocabulary | purego | 1 | 60.135 | 3.514 | 17.11× | 2.133 | 40130984 | 1651825 | 1640849 |
| many | purego | 1 | 116.731 | 20.633 | 5.66× | 20.078 | 14075360 | 779502 | 708068 |
| partial | purego | 1 | 10.776 | 1.889 | 5.71× | 0.732 | 13291349 | 274160 | 262544 |
| separated | purego | 1 | 2.278 | 1.347 | 1.69× | 0.307 | 9112689 | 239508 | 230913 |
| flags | purego | 1 | 1.943 | 2.007 | 0.97× | 1.841 | 386584 | 386568 | 181761 |
| control | purego | 1 | 1.579 | 1.584 | 1.00× | 2.002 | 2331563 | 2331565 | 115457 |
| narrow | purego | 12 | 2.065 | 1.966 | 1.05× | 1.488 | 140394 | 140152 | 144245 |
| medium | purego | 12 | 2.600 | 1.444 | 1.80× | 1.232 | 165671 | 342451 | 182075 |
| odd | purego | 12 | 7.833 | 1.654 | 4.74× | 1.381 | 9086886 | 365752 | 213282 |
| wide | purego | 12 | 13.796 | 1.530 | 9.02× | 1.177 | 18407621 | 434233 | 329436 |
| vocabulary | purego | 12 | 26.611 | 2.393 | 11.12× | 1.888 | 41339427 | 1767857 | 1640993 |
| many | purego | 12 | 35.038 | 6.309 | 5.55× | 5.993 | 15263746 | 942749 | 746160 |
| partial | purego | 12 | 4.234 | 0.753 | 5.62× | 0.465 | 13336394 | 352717 | 262609 |
| separated | purego | 12 | 1.319 | 0.477 | 2.77× | 0.237 | 9151608 | 313423 | 230961 |
| flags | purego | 12 | 1.021 | 1.019 | 1.00× | 1.304 | 386805 | 386788 | 181963 |
| control | purego | 12 | 0.945 | 0.944 | 1.00× | 1.212 | 83041 | 83040 | 132272 |

## External comparisons

The [driver](../../../lloyd_compare.py) times three warm fits with
already converted CSR input for both libraries. The table gives
milliseconds per fit and divides the faster scikit-learn CSR median
by GoAI time. Iterations show scikit-learn CSR Lloyd's count and the
configured cap. The driver checks every center against Lloyd and
Elkan, recomputes means from GoAI labels and requires exact label
agreement on converged CSR runs. Scikit-learn reassigns observations
at the iteration limit. GoAI returns the labels used for its last
centroid update.

The [one-worker](lc-1.csv) and [twelve-worker](lc-12.csv) files
separately report dense scikit-learn results, including the maximum
label count difference, center discrepancy and relative inertia
difference. Several fixtures contain exact ties among initial
scores. Centering the data in dense scikit-learn can change how
these ties resolve. The dense runs can converge to different local
optima and are excluded from the matched CSR ratios.

The largest center difference versus scikit-learn CSR was 3.55e-15.
All nine converged label arrays agreed. On partial the extra final
reassignment in scikit-learn changed 138 labels. The dense scikit-learn
runs differed by up to 1013 labels. The narrow, flags and control
cases illustrate that existing dense GoAI paths can beat CSR input
when indexing or validation costs dominate.

| Case | Workers | GoAI CSR | Lloyd CSR | Elkan CSR | Ratio | Iterations | Different labels |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 1 | 1.203 | 12.723 | 9.672 | 8.04× | 7/12 | 0 |
| flags | 1 | 1.405 | 2.698 | 8.075 | 1.92× | 12/30 | 0 |
| many | 1 | 9.521 | 39.384 | 36.629 | 3.85× | 35/100 | 0 |
| medium | 1 | 1.331 | 3.363 | 7.016 | 2.53× | 12/100 | 0 |
| narrow | 1 | 1.587 | 2.410 | 5.408 | 1.52× | 16/100 | 0 |
| odd | 1 | 1.487 | 2.378 | 5.619 | 1.60× | 13/100 | 0 |
| partial | 1 | 0.527 | 1.275 | 4.428 | 2.42× | 3/3 | 138 |
| separated | 1 | 0.232 | 0.967 | 2.114 | 4.16× | 2/100 | 0 |
| vocabulary | 1 | 1.708 | 3.902 | 7.475 | 2.28× | 8/100 | 0 |
| wide | 1 | 1.258 | 2.998 | 6.802 | 2.38× | 10/100 | 0 |
| control | 12 | 0.946 | 6.591 | 15.776 | 6.97× | 7/12 | 0 |
| flags | 12 | 1.137 | 5.218 | 45.910 | 4.59× | 12/30 | 0 |
| many | 12 | 4.120 | 21.558 | 184.123 | 5.23× | 35/100 | 0 |
| medium | 12 | 1.086 | 5.707 | 38.789 | 5.26× | 12/100 | 0 |
| narrow | 12 | 1.413 | 6.259 | 28.566 | 4.43× | 16/100 | 0 |
| odd | 12 | 1.225 | 4.594 | 29.680 | 3.75× | 13/100 | 0 |
| partial | 12 | 0.429 | 2.914 | 26.226 | 6.79× | 3/3 | 138 |
| separated | 12 | 0.212 | 2.208 | 10.619 | 10.43× | 2/100 | 0 |
| vocabulary | 12 | 1.782 | 7.074 | 36.532 | 3.97× | 8/100 | 0 |
| wide | 12 | 1.058 | 5.306 | 38.020 | 5.02× | 10/100 | 0 |

## Reproduction

Run at this revision from the repository root with the Python
dependencies listed above and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" f89d79144
cp classic/lloyd_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/old" "$tmp/new"
for tag in '' purego; do
  (cd "$tmp/base" && go test -tags="$tag" -c ./classic -o "$tmp/old$tag.test")
  go test -tags="$tag" -c ./classic -o "$tmp/new$tag.test"
  for p in 1 12; do
    GOAI_LLOYD_DIR="$tmp/old" GOMAXPROCS=$p "$tmp/old$tag.test" -test.run '^TestExportLloydSparse$'
    for kind in Sparse CSR; do
      GOAI_LLOYD_DIR="$tmp/new" GOMAXPROCS=$p "$tmp/new$tag.test" -test.run "^TestExportLloyd$kind$"
      diff -qr "$tmp/old" "$tmp/new"
    done
    for v in old new new old old new; do
      echo "$v"
      GOMAXPROCS=$p "$tmp/$v$tag.test" -test.run '^$' -test.bench '^BenchmarkLloyd(Sparse|CSR)$' -test.benchmem -test.benchtime 120ms
    done
  done
done
for p in 1 12; do
  VECLIB_MAXIMUM_THREADS=$p python3 internal/benchcompare/lloyd_compare.py "$tmp/new.test" --csr --workers "$p" --rounds 3
done
git -C "$tmp/base" restore classic/lloyd_workload_test.go
git worktree remove "$tmp/base"
```
