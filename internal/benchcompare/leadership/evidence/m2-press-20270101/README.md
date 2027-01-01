# Leave-one-out linear regression on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. The
[seeded fixtures](../../../../../classic/press_workload_test.go) use
standard normal features and a response of 3 + 2(x₀ − x₁) plus
independent standard normal noise. Each call returns one prediction
per row with that row excluded from its own fit.

| Case | Rows | Features | Method on this host |
|---|---:|---:|---|
| tiny | 32 | 3 | QR |
| small | 256 | 8 | Cholesky |
| medium | 1024 | 20 | Cholesky |
| tall | 4096 | 20 | Cholesky |
| wide | 1024 | 100 | Cholesky |
| odd | 2051 | 33 | Cholesky |
| large | 8192 | 64 | Cholesky |
| offset | 1024 | 20 | QR fallback after adding 10⁶ to x₀ |
| correlated | 1024 | 20 | QR fallback with x₁ replaced by x₀ + 10⁻⁵x₁ |
| leverage | 1024 | 20 | QR fallback with x₀ set to 300 in the first row |

## Method and limitations

For an intercept-augmented design A, the Cholesky factor L satisfies
LLᵀ = AᵀA. The leverage of row a is the squared norm of the solution
of Lz = a. Computing these norms in batches avoids storing Q.
The target mean is removed before forming the right-hand side.
The final prediction subtracts the full-fit residual divided by
one minus leverage from the observed response.

Normal equations square the design's condition number. The shortcut
is limited to 128–65536 rows, 2–128 features and at least eight rows
per feature. A failed factorization, a bound of at least 128 on the
factor's infinity-norm condition number, leverage at or above 0.75
or a nonfinite prediction sends the entire problem to centered QR.
The thresholds are conservative dispatch choices. QR retains the
original checks for collinearity and loss of rank after row removal.

## Paired timings

Native times and allocated bytes are medians across five interleaved
140 ms samples. Ratios divide the median at 8b69929af by the new median
at the same worker limit and build tags. Logs cover [native one](paired-1.txt),
[native twelve](paired-12.txt), [pure Go one](pairedpurego-1.txt) and
[pure Go twelve](pairedpurego-12.txt).

| Case | Workers | Before ms | After ms | Speedup | Pure Go speedup | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny | 1 | 0.0036 | 0.0031 | 1.16× | 1.13× | 3744 | 3744 |
| small | 1 | 0.0347 | 0.0073 | 4.74× | 2.93× | 53136 | 3748 |
| medium | 1 | 0.4278 | 0.0653 | 6.55× | 4.86× | 636208 | 14212 |
| tall | 1 | 1.8065 | 0.2458 | 7.35× | 5.19× | 2528560 | 38788 |
| wide | 1 | 3.7531 | 0.6685 | 5.61× | 2.44× | 2652912 | 102964 |
| odd | 1 | 1.7362 | 0.2194 | 7.91× | 3.32× | 1939632 | 32372 |
| large | 1 | 14.4379 | 2.3718 | 6.09× | 2.40× | 13726320 | 109620 |
| offset | 1 | 0.3823 | 0.5203 | 0.73× | 0.91× | 636208 | 650400 |
| correlated | 1 | 0.3936 | 0.4533 | 0.87× | 0.92× | 636208 | 650400 |
| leverage | 1 | 0.4188 | 0.4563 | 0.92× | 0.85× | 636208 | 650581 |
| tiny | 12 | 0.0028 | 0.0029 | 0.95× | 1.15× | 3744 | 3744 |
| small | 12 | 0.0243 | 0.0071 | 3.44× | 2.90× | 53136 | 3748 |
| medium | 12 | 0.3591 | 0.1008 | 3.56× | 6.26× | 767308 | 14408 |
| tall | 12 | 1.5857 | 0.2388 | 6.64× | 10.99× | 3052925 | 38986 |
| wide | 12 | 2.6655 | 0.4394 | 6.07× | 5.73× | 3439982 | 103288 |
| odd | 12 | 1.5786 | 0.2445 | 6.46× | 8.71× | 2472501 | 30629 |
| large | 12 | 9.9159 | 1.2188 | 8.14× | 9.22× | 16872477 | 109927 |
| offset | 12 | 0.4370 | 0.5543 | 0.79× | 0.87× | 767299 | 781676 |
| correlated | 12 | 0.4212 | 0.5676 | 0.74× | 0.88× | 767297 | 781670 |
| leverage | 12 | 0.4102 | 0.3958 | 1.04× | 0.84× | 767299 | 781874 |

## External controls

The [driver](../../../press_compare.py) measures seven 100 ms Go
samples and seven Python calls after warm-up. It uses three timed
calls after warm-up for the more expensive scikit-learn refits on
five shapes. All results are medians. GOMAXPROCS controls Go workers.
VECLIB_MAXIMUM_THREADS, OMP_NUM_THREADS and threadpoolctl limit native
libraries. The cross-validation job count matches the worker limit.

NumPy computes the unpenalized predictions by reduced QR after two
centering passes. Scikit-learn cross_val_predict with LeaveOneOut
fits LinearRegression once per row. RidgeCV is a timing comparison
only. It uses a positive penalty of 10⁻⁹ and stores validation results,
so it solves a different problem. The [serial](compare-1.csv) and
[parallel](compare-12.csv) files include maximum absolute errors.
Portable comparisons use the [one-worker](purego-1.csv) and
[twelve-worker](purego-12.csv) QR baselines.

| Case | Workers | GoAI ms | NumPy QR ms | RidgeCV ms | Refit ms | QR / GoAI | RidgeCV / GoAI |
|---|---:|---:|---:|---:|---:|---:|---:|
| correlated | 1 | 0.3440 | 0.3324 | 0.3815 |  | 0.97× | 1.11× |
| large | 1 | 2.2480 | 11.6257 | 1.8757 |  | 5.17× | 0.83× |
| leverage | 1 | 0.3567 | 0.3300 | 0.3647 |  | 0.93× | 1.02× |
| medium | 1 | 0.0656 | 0.3289 | 0.3663 | 590.18 | 5.01× | 5.58× |
| odd | 1 | 0.2175 | 1.5745 | 0.5935 |  | 7.24× | 2.73× |
| offset | 1 | 0.3467 | 0.3315 | 0.3761 |  | 0.96× | 1.08× |
| small | 1 | 0.0073 | 0.0561 | 0.2646 | 87.73 | 7.64× | 36.03× |
| tall | 1 | 0.2717 | 1.3982 | 0.6243 | 5655.94 | 5.15× | 2.30× |
| tiny | 1 | 0.0036 | 0.0250 | 0.2426 | 10.11 | 7.02× | 68.11× |
| wide | 1 | 0.6799 | 2.8224 | 1.2205 | 3429.75 | 4.15× | 1.80× |
| correlated | 12 | 0.3561 | 0.3320 | 0.3791 |  | 0.93× | 1.06× |
| large | 12 | 0.7103 | 13.2854 | 1.9085 |  | 18.70× | 2.69× |
| leverage | 12 | 0.3859 | 0.3311 | 0.3713 |  | 0.86× | 0.96× |
| medium | 12 | 0.0704 | 0.3296 | 0.3655 | 157.59 | 4.68× | 5.19× |
| odd | 12 | 0.1460 | 2.0315 | 0.7806 |  | 13.91× | 5.34× |
| offset | 12 | 0.3551 | 0.3326 | 0.3731 |  | 0.94× | 1.05× |
| small | 12 | 0.0066 | 0.0553 | 0.2613 | 40.89 | 8.42× | 39.80× |
| tall | 12 | 0.1519 | 1.5126 | 0.6302 | 1062.23 | 9.96× | 4.15× |
| tiny | 12 | 0.0024 | 0.0259 | 0.2492 | 15.01 | 10.70× | 102.95× |
| wide | 12 | 0.3228 | 3.3141 | 1.2608 | 934.44 | 10.27× | 3.91× |

## Findings

Maximum absolute prediction differences were below 1.4e-12 versus
the previous GoAI build, 1.32e-10 versus NumPy QR and 3.5e-14 versus
the five scikit-learn refit controls. All three fallback cases matched
GoAI's previous predictions exactly on both builds at both worker
limits. Trying the shortcut before reverting to QR increased the
one-worker offset median from 0.38 to 0.52 ms.

The tall case allocated about 39 KB at twelve workers versus 3.05 MB
previously. RidgeCV was faster on the large serial workload and the
high-leverage parallel workload. The NumPy QR control was faster on
all three fallback cases. Timings on a shared host vary with load.

## Reproduction

Run at repository root with scikit-learn, NumPy and threadpoolctl installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 8b69929af
cp classic/press_workload_test.go "$tmp/base/classic/"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
 go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 for w in 1 12;do
  for phase in before after after before before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkPRESS$' -test.benchmem -test.benchtime=140ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 export VECLIB_MAXIMUM_THREADS=$w OMP_NUM_THREADS=$w
 python3 internal/benchcompare/press_compare.py "$tmp/beforepurego.test" "$tmp/afterpurego.test" --workers "$w" --check-only >$tmp/purego-$w.csv
 python3 internal/benchcompare/press_compare.py "$tmp/before.test" "$tmp/after.test" --workers "$w" >$tmp/compare-$w.csv
done
rm "$tmp/base/classic/press_workload_test.go"
git worktree remove "$tmp/base"
```
