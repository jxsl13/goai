# Support vector classification on binary features

Apple M2 Pro, darwin/arm64, Go 1.27.5, Python 3.14.7, NumPy 2.5.1,
scikit-learn 1.9.0 and FAISS CPU 1.16.1 with ARM NEON.

The [fixture generator](../../../../../testdata/bench_svc_binary.py)
thresholds scikit-learn digits at 8 and predicts odd versus even
digits on a stratified split. The synthetic rows use independent
Bernoulli coordinates with a noisy threshold on the first 16 features.
Mixed uses the same training rows as dense and multiplies query
coordinates by 0.75. Continuous uses Gaussian data. Each case passes
the same explicit gamma to both fitters, derived from training variance.
C is 1 except for linear digits, where it is 0.1. The polynomial kernel
has degree three and zero offset.

| Case | Train | Features | Queries | Kernel | Probability of one |
|---|---:|---:|---:|---|---:|
| digits_rbf | 1541 | 64 | 256 | RBF | |
| digits_poly | 1541 | 64 | 256 | Polynomial | |
| digits_linear | 1541 | 64 | 256 | Linear | |
| tail | 513 | 127 | 129 | RBF | 0.5 |
| dense | 1024 | 256 | 129 | RBF | 0.5 |
| mixed | 1024 | 256 | 129 | RBF | 0.5 on training rows |
| sparse | 1024 | 512 | 129 | RBF | 0.04 |
| wide | 512 | 1024 | 129 | RBF | 0.25 |
| continuous | 512 | 64 | 128 | RBF | |

## Method

The binary index counts differing bits to obtain squared distances.
The dot product equals half the sum of the two populations minus
half their Hamming distance. A lookup table covers the d+1 possible
integer inputs. The experimental SIMD training build retains its
original exponential and band boundaries. Prediction keeps the
support-vector order and sends nonbinary rows to the general kernel.

The model retains packed support vectors alongside its existing float64
rows, one additional int32 count per support for dot products and
d+1 float64 table entries. Fitting includes packing and support selection.
Allocation traffic per call includes temporary storage and pool misses.

## Fit, decision scores and labels

Times are median microseconds. The paired Go runs use three interleaved
100 ms samples per build. Before, after and bytes per call refer to native
builds. Ratios divide old by new median at matching build tags and worker
limits. The scikit-learn columns time five warmed SVC calls. Fit includes
estimator construction. Predict measures the public label API. Scores
measures DecisionFunction or decision_function. Linear GoAI labels already
use a primal vector when the sign is unambiguous. GOMAXPROCS,
VECLIB_MAXIMUM_THREADS and threadpoolctl limit concurrency.

Go logs cover [native one](paired-1.txt), [native 12](paired-12.txt),
[purego one](pairedpurego-1.txt) and [purego 12](pairedpurego-12.txt).
The [one-worker](sklearn-1.csv) and [12-worker](sklearn-12.csv)
comparisons include convergence checks and held-out accuracy.

| Case | Workers | Before µs | After µs | Speedup | Pure Go speedup | sklearn µs | sklearn / GoAI | Old B/op | New B/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| digits_rbf/fit | 1 | 9338.87 | 2975.04 | 3.14× | 4.35× | 21407.96 | 7.20× | 496755 | 449656 |
| digits_rbf/scores | 1 | 886.59 | 185.94 | 4.77× | 9.59× | 5851.29 | 31.47× | 2048 | 2048 |
| digits_rbf/predict | 1 | 899.37 | 179.51 | 5.01× | 9.62× | 5830.38 | 32.48× | 2048 | 2048 |
| digits_poly/fit | 1 | 9600.78 | 5236.01 | 1.83× | 2.36× | 18170.71 | 3.47× | 353907 | 379384 |
| digits_poly/scores | 1 | 516.47 | 198.81 | 2.60× | 6.73× | 2086.00 | 10.49× | 2048 | 2048 |
| digits_poly/predict | 1 | 515.43 | 199.59 | 2.58× | 6.64× | 2040.83 | 10.22× | 2048 | 2048 |
| digits_linear/fit | 1 | 9689.83 | 5403.45 | 1.79× | 2.56× | 21595.71 | 4.00× | 486883 | 513896 |
| digits_linear/scores | 1 | 430.12 | 263.64 | 1.63× | 5.99× | 2514.79 | 9.54× | 2048 | 2048 |
| digits_linear/predict | 1 | 3.21 | 3.37 | 0.95× | 0.99× | 2473.46 | 733.53× | 2048 | 2048 |
| tail/fit | 1 | 4725.76 | 1017.02 | 4.65× | 7.09× | 10696.71 | 10.52× | 566109 | 585000 |
| tail/scores | 1 | 797.67 | 108.43 | 7.36× | 13.41× | 4864.88 | 44.87× | 1152 | 1152 |
| tail/predict | 1 | 801.83 | 106.92 | 7.50× | 13.49× | 4844.88 | 45.31× | 1152 | 1152 |
| dense/fit | 1 | 31448.88 | 4129.41 | 7.62× | 11.29× | 61678.38 | 14.94× | 4207152 | 2178072 |
| dense/scores | 1 | 2946.62 | 232.77 | 12.66× | 18.92× | 12059.42 | 51.81× | 1152 | 1152 |
| dense/predict | 1 | 2941.58 | 229.89 | 12.80× | 19.13× | 12212.79 | 53.12× | 1152 | 1152 |
| mixed/fit | 1 | 30631.19 | 4108.44 | 7.46× | 11.38× | 62320.54 | 15.17× | 4207152 | 2178072 |
| mixed/scores | 1 | 2990.34 | 3058.98 | 0.98× | 0.98× | 12005.79 | 3.92× | 1152 | 1152 |
| mixed/predict | 1 | 2981.71 | 3162.76 | 0.94× | 0.98× | 12135.38 | 3.84× | 1152 | 1152 |
| sparse/fit | 1 | 62919.31 | 4626.16 | 13.60× | 18.78× | 106793.58 | 23.08× | 8522800 | 4464664 |
| sparse/scores | 1 | 6089.47 | 309.10 | 19.70× | 26.33× | 23463.46 | 75.91× | 1152 | 1152 |
| sparse/predict | 1 | 6135.12 | 304.73 | 20.13× | 26.53× | 23377.54 | 76.72× | 1152 | 1152 |
| wide/fit | 1 | 32843.81 | 1784.40 | 18.41× | 22.00× | 39484.50 | 22.13× | 8465588 | 4346440 |
| wide/scores | 1 | 6108.43 | 246.93 | 24.74× | 28.17× | 52502.71 | 212.62× | 1152 | 1152 |
| wide/predict | 1 | 6131.99 | 247.03 | 24.82× | 28.00× | 47439.33 | 192.04× | 1152 | 1152 |
| continuous/fit | 1 | 2826.61 | 2801.77 | 1.01× | 0.99× | 6649.58 | 2.37× | 299052 | 299084 |
| continuous/scores | 1 | 395.31 | 398.26 | 0.99× | 1.00× | 2659.29 | 6.68× | 1024 | 1024 |
| continuous/predict | 1 | 394.77 | 396.90 | 0.99× | 1.00× | 2647.25 | 6.67× | 1024 | 1024 |
| digits_rbf/fit | 12 | 10131.45 | 2900.55 | 3.49× | 3.33× | 21573.67 | 7.44× | 744447 | 449672 |
| digits_rbf/scores | 12 | 215.08 | 54.35 | 3.96× | 6.29× | 6468.25 | 119.02× | 2160 | 2160 |
| digits_rbf/predict | 12 | 217.28 | 55.44 | 3.92× | 6.10× | 6432.04 | 116.02× | 2194 | 2163 |
| digits_poly/fit | 12 | 9824.52 | 5130.37 | 1.91× | 1.99× | 18746.50 | 3.65× | 487200 | 379405 |
| digits_poly/scores | 12 | 122.66 | 62.68 | 1.96× | 4.47× | 2058.58 | 32.84× | 2160 | 2160 |
| digits_poly/predict | 12 | 124.44 | 60.87 | 2.04× | 4.41× | 2075.54 | 34.10× | 2160 | 2160 |
| digits_linear/fit | 12 | 10194.32 | 5298.54 | 1.92× | 2.21× | 21889.71 | 4.13× | 488272 | 513913 |
| digits_linear/scores | 12 | 106.99 | 72.66 | 1.47× | 4.69× | 2631.29 | 36.21× | 2160 | 2163 |
| digits_linear/predict | 12 | 3.24 | 3.24 | 1.00× | 1.00× | 2548.75 | 786.17× | 2048 | 2048 |
| tail/fit | 12 | 5480.75 | 990.33 | 5.53× | 5.65× | 10766.75 | 10.87× | 684964 | 585000 |
| tail/scores | 12 | 191.93 | 39.38 | 4.87× | 8.88× | 4981.21 | 126.49× | 1264 | 1264 |
| tail/predict | 12 | 190.97 | 39.98 | 4.78× | 8.94× | 4960.33 | 124.08× | 1264 | 1264 |
| dense/fit | 12 | 25034.68 | 3983.37 | 6.28× | 5.34× | 62691.33 | 15.74× | 4301364 | 2178093 |
| dense/scores | 12 | 634.67 | 72.47 | 8.76× | 11.01× | 12448.04 | 171.76× | 1264 | 1264 |
| dense/predict | 12 | 638.41 | 68.14 | 9.37× | 13.43× | 12534.42 | 183.94× | 1264 | 1264 |
| mixed/fit | 12 | 24919.09 | 3920.83 | 6.36× | 5.28× | 63290.54 | 16.14× | 4301016 | 2178093 |
| mixed/scores | 12 | 643.44 | 671.86 | 0.96× | 1.04× | 12232.88 | 18.21× | 1264 | 1264 |
| mixed/predict | 12 | 626.56 | 677.69 | 0.92× | 0.99× | 12502.25 | 18.45× | 1264 | 1319 |
| sparse/fit | 12 | 36416.81 | 4526.66 | 8.04× | 6.38× | 105588.29 | 23.33× | 8622226 | 4464685 |
| sparse/scores | 12 | 1206.50 | 94.02 | 12.83× | 18.34× | 23220.96 | 246.97× | 1264 | 1264 |
| sparse/predict | 12 | 1206.21 | 85.28 | 14.14× | 18.06× | 23857.62 | 279.75× | 1265 | 1264 |
| wide/fit | 12 | 21557.28 | 1665.76 | 12.94× | 8.74× | 49097.62 | 29.47× | 8517163 | 4346462 |
| wide/scores | 12 | 1152.19 | 76.68 | 15.03× | 19.23× | 54484.75 | 710.53× | 1264 | 1264 |
| wide/predict | 12 | 1153.66 | 81.93 | 14.08× | 20.12× | 77967.75 | 951.69× | 1265 | 1264 |
| continuous/fit | 12 | 3245.65 | 3429.40 | 0.95× | 1.01× | 7001.54 | 2.04× | 364907 | 367126 |
| continuous/scores | 12 | 99.32 | 109.46 | 0.91× | 0.98× | 3399.62 | 31.06× | 1136 | 1136 |
| continuous/predict | 12 | 99.81 | 108.33 | 0.92× | 0.98× | 2882.12 | 26.61× | 1136 | 1136 |

## Results and limitations

The 1024-feature RBF fit fell from 32.84 to 1.78 ms with one worker.
Its 129 scores fell from 6.108 to 0.247 ms. The mixed case benefits
during fitting but has to check for nonbinary queries during prediction.
In the initial 12-worker sample, mixed predictions took about 8% longer
and continuous scores took about 10% longer. The linear and polynomial
digits fits allocated more bytes at one worker.

A [longer repeat](repeat-12.txt) at 12 workers used five interleaved
250 ms samples. Wide scoring improved from 1.915 to 0.143 ms,
mixed scores took about 4% longer and continuous scores about 10%
longer. The [repeated scikit-learn run](sklearn-repeat-12.csv)
took 50.33 ms for wide scoring. These timings varied on a shared
machine. The scikit-learn ratios concern the public SVC API.

## Same-parameter score comparison

The [one-worker](packed-1.csv) and [12-worker](packed-12.csv) runs
use the fitted GoAI support vectors, signed coefficients and intercept.
FAISS computes all Hamming distances on packed rows. NumPy converts
those counts to kernel values and performs the final matrix-vector
product. Support packing and table construction are outside the timed
region. Each call includes packing queries and allocating the distance
matrix. The dense NumPy comparison uses a matrix product to index the
same table for nonlinear kernels. The linear case uses a precomputed
primal vector. All measurements use five warmed calls.

| Case | Workers | GoAI µs | FAISS + NumPy µs | NumPy µs | Best external / GoAI |
|---|---:|---:|---:|---:|---:|
| digits_rbf | 1 | 185.94 | 216.12 | 395.75 | 1.16× |
| digits_poly | 1 | 198.81 | 254.96 | 210.33 | 1.06× |
| digits_linear | 1 | 263.64 | 324.58 | 3.58 | 0.01× |
| tail | 1 | 108.43 | 128.25 | 235.67 | 1.18× |
| dense | 1 | 232.77 | 300.42 | 529.83 | 1.29× |
| sparse | 1 | 309.10 | 368.17 | 820.83 | 1.19× |
| wide | 1 | 246.93 | 311.67 | 788.79 | 1.26× |
| digits_rbf | 12 | 54.35 | 203.42 | 386.29 | 3.74× |
| digits_poly | 12 | 62.68 | 261.92 | 214.00 | 3.41× |
| digits_linear | 12 | 72.66 | 333.79 | 2.92 | 0.04× |
| tail | 12 | 39.38 | 129.00 | 245.00 | 3.28× |
| dense | 12 | 72.47 | 262.04 | 544.83 | 3.62× |
| sparse | 12 | 94.02 | 345.29 | 767.38 | 3.67× |
| wide | 12 | 76.68 | 319.04 | 590.92 | 4.16× |

The direct NumPy primal score led on linear digits. GoAI preserves
the original support summation order for DecisionFunction. Reordering
that calculation can change low bits. The largest absolute difference
from the same-parameter references was below 4.62e-14.

## Correctness

All nine working-set reports matched the baseline byte for byte
at matching worker limits in native, purego and experimental SIMD
builds. The reports include optimizer steps, training alphas, intercept
and training and query decisions. The driver checks box constraints,
dual balance and the KKT gap. All gaps were below 0.001 and the
largest balance error was below 5.33e-15. Scikit-learn and GoAI fit
separate models and agreed on every held-out label. Their maximum
absolute score difference was below 0.00275. Additional tests compare
kernel columns with the general path, alternate fractional and binary
queries, and verify a refit discards the old index.

## Reproduction

Run at repository root with scikit-learn, NumPy, faiss-cpu and threadpoolctl
installed.

```sh
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 95cca713a
mkdir "$tmp/before" "$tmp/after" "$tmp/packed"
python3 testdata/bench_svc_binary.py "$tmp/cases.json"
export GOAI_SVC_CASES=$tmp/cases.json
for tag in '' purego simd;do
 if [ "$tag" = simd ];then
  (cd "$tmp/base" && GOEXPERIMENT=simd go test -c ./classic -o "$tmp/beforesimd.test")
  GOEXPERIMENT=simd go test -c ./classic -o "$tmp/aftersimd.test"
 else
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after$tag.test"
 fi
 for w in 1 12;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SVC_OUTPUT=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestSVCWorkingSetReport$'
  done
  diff -qr "$tmp/before" "$tmp/after"
 done
done
git worktree remove "$tmp/base"
for tag in '' purego;do
 for w in 1 12;do
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w $tmp/$phase$tag.test -test.run '^$' -test.bench '^Benchmark(SVCWorkingSets|SVCPrediction)$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for w in 1 12;do
 GOMAXPROCS=$w GOAI_SVC_OUTPUT=$tmp/after $tmp/after.test -test.run '^TestSVCWorkingSetReport$'
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_svc_binary.py $tmp/cases.json --reports $tmp/after --workers $w >$tmp/sklearn-$w.csv
done
for w in 1 12;do
 GOMAXPROCS=$w GOAI_SVC_CASES=$tmp/cases.json GOAI_SVC_OUTPUT=$tmp/packed $tmp/after.test -test.run '^TestSVCWorkingSetReport$'
 VECLIB_MAXIMUM_THREADS=$w python3 testdata/bench_svc_binary.py $tmp/cases.json --reports $tmp/packed --workers $w --packed >$tmp/packed-$w.csv
 cat $tmp/packed-$w.csv
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=12 $tmp/$phase.test -test.run '^$' -test.bench '^Benchmark(SVCWorkingSets|SVCPrediction)$/(continuous|mixed|wide)$' -test.benchmem -test.benchtime=250ms
done >$tmp/repeat-12.txt
VECLIB_MAXIMUM_THREADS=12 python3 testdata/bench_svc_binary.py $tmp/cases.json --reports $tmp/packed --workers 12 >$tmp/sklearn-repeat-12.csv
```
