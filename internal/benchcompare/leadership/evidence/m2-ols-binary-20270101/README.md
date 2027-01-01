# Ordinary least squares on binary and continuous features

Apple M2 Pro, darwin/arm64, Go 1.27.5, NumPy 2.5.1, SciPy 1.18.0
and scikit-learn 1.9.0. All [fixtures](../../../../../classic/ols_workload_test.go)
use float64 inputs with a linear target, an intercept and Gaussian noise.
The first five cases draw independent Bernoulli features with probability
1/2 except sparseflags, which uses 1/16. Training shapes are 4096×64,
8193×127, 4096×256, 8192×192 and 2048×384 respectively. Each has 512
separate query rows. The Gaussian control has the same shape as wideflags.
The remaining eight cases follow the [earlier protocol](../m2-ols-20261231/README.md).

For binary features, the lower triangle of the Gram matrix counts
shared set bits between columns. Ordered sums over active rows preserve
the floating-point reduction order of the target products. On ARM64 the
blocked Cholesky solver now handles padded and contiguous workspaces.
The normal equations still square the condition number. These fixtures
do not establish accuracy on ill-conditioned or rank-deficient problems.

## Paired fits

Median of three interleaved 100 ms benchmark samples per revision.
Times and allocated bytes per fit are for the native build. Ratios divide
the baseline time by the new time for each build and worker limit.
See [native one](paired-1.txt), [native twelve](paired-12.txt),
[portable one](pairedpurego-1.txt) and [portable twelve](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| flags | 1 | 0.7486 | 0.3302 | 2.27× | 3.08× | 43440 | 76340 |
| oddflags | 1 | 5.3423 | 1.7829 | 3.00× | 4.08× | 143600 | 282996 |
| denseflags | 1 | 14.5337 | 1.9017 | 7.64× | 4.52× | 549618 | 680820 |
| sparseflags | 1 | 2.4687 | 1.5419 | 1.60× | 0.80× | 317952 | 514804 |
| wideflags | 1 | 18.4618 | 3.0384 | 6.08× | 3.35× | 14882974 | 1315444 |
| gaussian | 1 | 17.7748 | 20.0617 | 0.89× | 0.90× | 14882974 | 14882974 |
| tiny | 1 | 0.0006 | 0.0006 | 1.00× | 0.98× | 560 | 560 |
| small | 1 | 0.0071 | 0.0072 | 0.99× | 0.94× | 3744 | 3744 |
| odd | 1 | 0.0675 | 0.0706 | 0.96× | 1.08× | 11536 | 11536 |
| medium | 1 | 0.7700 | 0.7681 | 1.00× | 1.18× | 43440 | 43440 |
| tall | 1 | 9.1764 | 8.8859 | 1.03× | 0.83× | 93808 | 93808 |
| wide | 1 | 4.3574 | 4.0151 | 1.09× | 0.71× | 549616 | 549616 |
| sparse | 1 | 1.0805 | 1.0921 | 0.99× | 0.95× | 143616 | 143616 |
| rare | 1 | 2.0563 | 1.2101 | 1.70× | 0.86× | 549504 | 549504 |
| flags | 12 | 0.2825 | 0.1683 | 1.68× | 1.86× | 43669 | 76559 |
| oddflags | 12 | 1.4323 | 0.6106 | 2.35× | 3.24× | 143776 | 283243 |
| denseflags | 12 | 3.3385 | 0.8954 | 3.73× | 3.05× | 549797 | 681019 |
| sparseflags | 12 | 1.3190 | 0.6472 | 2.04× | 1.18× | 588611 | 515000 |
| wideflags | 12 | 6.7597 | 1.6528 | 4.09× | 1.87× | 19427957 | 1315658 |
| gaussian | 12 | 6.9419 | 5.2364 | 1.33× | 1.00× | 19733734 | 18628866 |
| tiny | 12 | 0.0006 | 0.0005 | 1.04× | 1.03× | 560 | 560 |
| small | 12 | 0.0072 | 0.0073 | 0.98× | 1.00× | 3744 | 3744 |
| odd | 12 | 0.0580 | 0.0630 | 0.92× | 1.00× | 11712 | 11712 |
| medium | 12 | 0.2746 | 0.2692 | 1.02× | 1.00× | 43617 | 43616 |
| tall | 12 | 1.9014 | 1.8805 | 1.01× | 1.00× | 93984 | 93984 |
| wide | 12 | 1.5413 | 0.9653 | 1.60× | 0.99× | 549809 | 549811 |
| sparse | 12 | 0.6936 | 0.6102 | 1.14× | 1.01× | 414273 | 414272 |
| rare | 12 | 1.2961 | 0.9769 | 1.33× | 1.01× | 684993 | 684994 |

## External fit comparisons

The [driver](../../../ols_compare.py) measures five 100 ms Go samples and
five Python calls after warm-up. Input generation and export are untimed.
GoAI includes detection and packing. The dense scikit-learn estimator
uses LinearRegression. NumPy forms the normal equations and calls solve.
Sparse cases also include scikit-learn with preconverted CSR at tolerance
1e-12 in the best reference time. See [one worker](compare-1.csv) and
[twelve workers](compare-12.csv) for prediction timings, CSR and errors.
GOMAXPROCS, VECLIB_MAXIMUM_THREADS and threadpoolctl limit concurrency.

| Case | Workers | GoAI ms | sklearn ms | NumPy ms | sklearn / GoAI | Best reference / GoAI |
|---|---:|---:|---:|---:|---:|---:|
| flags | 1 | 0.2974 | 5.3159 | 0.1628 | 17.87× | 0.55× |
| oddflags | 1 | 1.6629 | 22.9531 | 0.8715 | 13.80× | 0.52× |
| denseflags | 1 | 1.7587 | 35.6450 | 1.4506 | 20.27× | 0.82× |
| sparseflags | 1 | 1.4091 | 46.4202 | 1.4346 | 32.94× | 1.02× |
| wideflags | 1 | 2.5742 | 43.9364 | 1.7605 | 17.07× | 0.68× |
| gaussian | 1 | 15.1203 | 37.3355 | 1.6657 | 2.47× | 0.11× |
| tiny | 1 | 0.0005 | 0.1911 | 0.0084 | 351.91× | 15.42× |
| small | 1 | 0.0068 | 0.2470 | 0.0174 | 36.47× | 2.57× |
| odd | 1 | 0.0644 | 0.7100 | 0.0502 | 11.02× | 0.78× |
| medium | 1 | 0.7332 | 5.3668 | 0.1651 | 7.32× | 0.23× |
| tall | 1 | 7.9346 | 33.6901 | 1.7084 | 4.25× | 0.22× |
| wide | 1 | 3.6109 | 12.9624 | 0.6167 | 3.59× | 0.17× |
| sparse | 1 | 1.0169 | 28.2210 | 0.7795 | 27.75× | 0.77× |
| rare | 1 | 1.1760 | 33.6257 | 1.4353 | 28.59× | 1.22× |
| flags | 12 | 0.1679 | 6.2350 | 0.1644 | 37.14× | 0.98× |
| oddflags | 12 | 0.5932 | 26.5430 | 0.8668 | 44.75× | 1.46× |
| denseflags | 12 | 0.8509 | 37.6796 | 1.4181 | 44.28× | 1.67× |
| sparseflags | 12 | 0.5929 | 47.5462 | 1.4817 | 80.19× | 2.50× |
| wideflags | 12 | 1.6080 | 39.3498 | 1.6717 | 24.47× | 1.04× |
| gaussian | 12 | 4.8395 | 39.5005 | 1.3355 | 8.16× | 0.28× |
| tiny | 12 | 0.0006 | 0.1992 | 0.0080 | 338.43× | 13.67× |
| small | 12 | 0.0072 | 0.2470 | 0.0158 | 34.25× | 2.20× |
| odd | 12 | 0.0579 | 0.7480 | 0.0499 | 12.91× | 0.86× |
| medium | 12 | 0.2704 | 6.2051 | 0.1651 | 22.95× | 0.61× |
| tall | 12 | 1.9654 | 36.5862 | 1.6606 | 18.62× | 0.84× |
| wide | 12 | 1.0020 | 13.2976 | 0.6155 | 13.27× | 0.61× |
| sparse | 12 | 0.6071 | 32.3537 | 0.7763 | 53.29× | 1.28× |
| rare | 12 | 0.8223 | 37.6829 | 1.4109 | 45.83× | 1.72× |

## Correctness and tradeoffs

On this host all 14 exports matched 494cc8a84 byte for byte for both
builds at both worker limits, including coefficients, intercepts and
held-out predictions. The maximum absolute deviation from any external
reference across both operations was below 4.7e-12.

The extra column storage increased native one-worker allocations for the
first four binary cases. For wideflags, avoiding the augmented matrix and
backend temporaries cut allocation from 14.88 MB to 1.32 MB per fit.
NumPy won four of five binary cases at one worker. At twelve workers
GoAI beat NumPy on four, with the largest margin on sparseflags.

Several serial controls varied across runs. A [repeat](recheck.txt)
with five interleaved 200 ms samples gave native Gaussian medians of
17.87 and 18.02 ms, compared with 17.77 and 20.06 ms above. The portable
serial sparseflags case retains sparse outer products and went from
2.67 to 2.53 ms on repeat. The tall control was 3–4% slower on repeat
in both builds. Small differences on this shared host are inconclusive.

## Reproduction

Run at repository root with NumPy, SciPy, scikit-learn and threadpoolctl installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 494cc8a84
cp classic/ols_workload_test.go "$tmp/base/classic/"
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_OLS_DIR=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestExportOLS$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkOLSWorkload$/./fit' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/ols_compare.py $tmp/after.test --workers "$w" >$tmp/compare-$w.csv
done
for tag in '' purego;do
 for phase in before after after before before after after before before after;do
  echo "$phase$tag"
  GOMAXPROCS=1 $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkOLSWorkload$/(gaussian|sparseflags|wide|tall)$/fit' -test.benchmem -test.benchtime=200ms
 done
done
```
