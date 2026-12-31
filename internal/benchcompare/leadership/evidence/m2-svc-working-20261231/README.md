# Support vector classification working sets on Apple M2 Pro

Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1. GoAI
baseline a00c6d5b3. The timings cover complete binary SVC fits.

## Method

The [fit driver](../../../../../testdata/bench_svc_working_sets.py)
builds 31 fixtures including standardized breast cancer and digit
data, the Go scorecard, linear, RBF and polynomial cases, overlapping
and separated classes, repeated observations and imbalanced classes.
The solvers receive the same training rows, labels and kernel settings.
Each model is evaluated on the same held-out queries.

The driver rotates the order of the previous Go build, current Go
build and scikit-learn across three campaigns per worker limit.
Each table entry is a median of nine samples. Go uses a 60 ms
benchmark target. Python uses batches calibrated to approximately
35 ms after warm-up. GOMAXPROCS sets Go concurrency. The driver
limits native BLAS and OpenMP workers to one. The CSV files contain
the individual samples and quality checks including the KKT gap,
margin violation, dual balance and held-out accuracy. The report
hashes cover iteration counts, alphas, training and held-out decisions
and intercepts.

The [expanded fixtures](../../../../../testdata/bench_svc_predict.py)
also include two noisy linear cases and four wide RBF cases. The
additional fit benchmarks use three interleaved samples per build
at a 100 ms target on a subset of those 37 fixtures. Ratios divide
old by new medians for the same build tags and worker limits. Pure
denotes purego. Memory columns use native 12-worker results.

## Implementation and memory

Kernel columns still enter the FIFO cache on demand. A fit can take
up to 32 slabs of 256 KiB for columns with 128 through 8192 entries.
After that, individual allocations and FIFO recycling apply. Idle
slabs are cleared and retained up to 8 MiB across the process.
Allocation traffic in the tables measures repeated calls with warm
buffers. A cold call can allocate more and unused space in the last
slab can increase resident memory.

On ARM64 two adjacent eight-row panels share a query load. Dense
gradient updates process eight entries together. The working-set
scans visit eligible rows in ascending index order and retain the
last minimizer on ties. The scalar loops handle the remaining rows.

## Results and limitations

All 31 native fit medians improved over a00c6d5b3 and led scikit-learn
at both worker limits. On digits parity at one worker, the linear fit
fell from 35.61 to 26.76 ms and the RBF fit from 10.44 to 7.61 ms.
The corresponding scikit-learn fits took 55.95 and 16.75 ms.
At 12 workers, tall-linear fell from 17.88 to 12.57 ms. These
measurements include model construction and preparation for prediction.

Each of the 37 expanded fit reports matched the previous implementation
byte for byte at the same worker limit in native and purego. In the
31-case scikit-learn comparison the largest measured GoAI KKT gap
was below 0.000986. One held-out linear digits decision differed in
sign from scikit-learn at both worker counts. The previous GoAI build
had the same difference.

In the additional 12-worker native runs the 8192-row noisy linear
fit improved 1.37× and allocation traffic fell from 69.01 to 60.62 MB.
The 1025-feature RBF case was about 1% slower. Short purego samples
varied, especially for overlap-poly. On the longer one-worker repeat
that case improved 5% and digits-parity-rbf was 2% slower.

## Fit comparison at a worker limit of 1

| Fixture | Old ms | New ms | sklearn ms | vs old | vs sklearn | Go accuracy | sklearn accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 1.88453 | 1.36581 | 3.71021 | 1.38× | 2.72× | 100.00% | 100.00% |
| breast-cancer-rbf | 0.64981 | 0.43425 | 1.33266 | 1.50× | 3.07× | 98.41% | 98.41% |
| breast-cancer-linear | 0.39700 | 0.25970 | 1.21497 | 1.53× | 4.68× | 96.83% | 96.83% |
| digits-parity-rbf | 10.44235 | 7.60774 | 16.75142 | 1.37× | 2.20× | 98.23% | 98.23% |
| overlap-rbf | 0.97728 | 0.71549 | 2.27324 | 1.37× | 3.18× | 69.91% | 69.91% |
| overlap-linear | 2.05017 | 1.42297 | 3.18594 | 1.44× | 2.24× | 69.91% | 69.91% |
| overlap-poly | 1.52646 | 1.14762 | 2.15530 | 1.33× | 1.88× | 69.03% | 69.03% |
| high-C-rbf | 0.09108 | 0.07717 | 0.41301 | 1.18× | 5.35× | 72.41% | 72.41% |
| high-C-linear | 0.34730 | 0.23925 | 0.55846 | 1.45× | 2.33× | 65.52% | 65.52% |
| duplicate-rbf | 0.58533 | 0.40173 | 1.61078 | 1.46× | 4.01× | 56.34% | 56.34% |
| duplicate-poly | 0.82955 | 0.57967 | 1.38949 | 1.43× | 2.40× | 71.83% | 71.83% |
| imbalance-rbf | 1.72707 | 1.10039 | 2.81660 | 1.57× | 2.56× | 89.77% | 89.77% |
| duplicate-linear | 0.68671 | 0.38642 | 1.41154 | 1.78× | 3.65× | 66.20% | 66.20% |
| digits-parity-linear | 35.60725 | 26.75726 | 55.94533 | 1.33× | 2.09× | 89.90% | 89.65% |
| tall-linear | 17.34867 | 11.66278 | 24.99625 | 1.49× | 2.14× | 72.06% | 72.06% |
| wide-linear | 3.54959 | 2.83932 | 16.30929 | 1.25× | 5.74× | 69.01% | 69.01% |
| rank-deficient-linear | 2.31623 | 1.49876 | 4.43711 | 1.55× | 2.96× | 70.21% | 70.21% |
| small-overlap-32x4-rbf | 0.00865 | 0.00809 | 0.27697 | 1.07× | 34.26× | 62.50% | 62.50% |
| small-separated-32x4-rbf | 0.00470 | 0.00449 | 0.27094 | 1.05× | 60.28× | 100.00% | 100.00% |
| small-overlap-64x4-rbf | 0.02608 | 0.02422 | 0.31651 | 1.08× | 13.07× | 70.00% | 70.00% |
| small-separated-64x4-rbf | 0.01360 | 0.01254 | 0.27345 | 1.08× | 21.80× | 100.00% | 100.00% |
| small-overlap-128x8-rbf | 0.10181 | 0.09129 | 0.49054 | 1.12× | 5.37× | 62.50% | 62.50% |
| small-separated-128x8-rbf | 0.03645 | 0.03302 | 0.32061 | 1.10× | 9.71× | 100.00% | 100.00% |
| small-overlap-256x12-rbf | 0.37894 | 0.31162 | 1.17220 | 1.22× | 3.76× | 70.00% | 70.00% |
| small-separated-256x12-rbf | 0.06913 | 0.05592 | 0.40388 | 1.24× | 7.22× | 100.00% | 100.00% |
| small-overlap-192x48-rbf | 0.38877 | 0.30589 | 1.15816 | 1.27× | 3.79× | 60.00% | 60.00% |
| small-separated-192x48-rbf | 0.15099 | 0.11825 | 0.49967 | 1.28× | 4.23× | 100.00% | 100.00% |
| small-overlap-96x4-rbf | 0.04855 | 0.04571 | 0.37191 | 1.06× | 8.14× | 70.00% | 70.00% |
| small-separated-96x4-rbf | 0.02009 | 0.01794 | 0.29176 | 1.12× | 16.27× | 100.00% | 100.00% |
| small-overlap-160x16-rbf | 0.20380 | 0.17103 | 0.69244 | 1.19× | 4.05× | 65.00% | 65.00% |
| small-separated-160x16-rbf | 0.04770 | 0.04018 | 0.33502 | 1.19× | 8.34× | 100.00% | 100.00% |

## Fit comparison at a worker limit of 12

| Fixture | Old ms | New ms | sklearn ms | vs old | vs sklearn | Go accuracy | sklearn accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 1.62081 | 1.52700 | 3.66320 | 1.06× | 2.40× | 100.00% | 100.00% |
| breast-cancer-rbf | 0.62215 | 0.42815 | 1.27849 | 1.45× | 2.99× | 98.41% | 98.41% |
| breast-cancer-linear | 0.39270 | 0.25179 | 1.15434 | 1.56× | 4.58× | 96.83% | 96.83% |
| digits-parity-rbf | 9.37536 | 8.87213 | 16.05310 | 1.06× | 1.81× | 98.23% | 98.23% |
| overlap-rbf | 0.93862 | 0.68829 | 2.18674 | 1.36× | 3.18× | 69.91% | 69.91% |
| overlap-linear | 1.98357 | 1.38178 | 3.13947 | 1.44× | 2.27× | 69.91% | 69.91% |
| overlap-poly | 1.47517 | 1.13584 | 2.14964 | 1.30× | 1.89× | 69.03% | 69.03% |
| high-C-rbf | 0.08384 | 0.07335 | 0.41746 | 1.14× | 5.69× | 72.41% | 72.41% |
| high-C-linear | 0.33755 | 0.23836 | 0.54332 | 1.42× | 2.28× | 65.52% | 65.52% |
| duplicate-rbf | 0.52164 | 0.39026 | 1.61397 | 1.34× | 4.14× | 56.34% | 56.34% |
| duplicate-poly | 0.75172 | 0.56747 | 1.33062 | 1.32× | 2.34× | 71.83% | 71.83% |
| imbalance-rbf | 1.58180 | 1.07505 | 2.73492 | 1.47× | 2.54× | 89.77% | 89.77% |
| duplicate-linear | 0.64157 | 0.37170 | 1.37072 | 1.73× | 3.69× | 66.20% | 66.20% |
| digits-parity-linear | 35.29608 | 26.92547 | 54.61696 | 1.31× | 2.03× | 89.90% | 89.65% |
| tall-linear | 17.87879 | 12.56687 | 24.68325 | 1.42× | 1.96× | 72.06% | 72.06% |
| wide-linear | 3.49877 | 2.79370 | 16.14202 | 1.25× | 5.78× | 69.01% | 69.01% |
| rank-deficient-linear | 2.21660 | 1.50074 | 4.26929 | 1.48× | 2.84× | 70.21% | 70.21% |
| small-overlap-32x4-rbf | 0.00754 | 0.00732 | 0.26334 | 1.03× | 35.96× | 62.50% | 62.50% |
| small-separated-32x4-rbf | 0.00427 | 0.00412 | 0.25553 | 1.04× | 62.08× | 100.00% | 100.00% |
| small-overlap-64x4-rbf | 0.02417 | 0.02235 | 0.29365 | 1.08× | 13.14× | 70.00% | 70.00% |
| small-separated-64x4-rbf | 0.01251 | 0.01173 | 0.26915 | 1.07× | 22.94× | 100.00% | 100.00% |
| small-overlap-128x8-rbf | 0.09728 | 0.08743 | 0.46733 | 1.11× | 5.34× | 62.50% | 62.50% |
| small-separated-128x8-rbf | 0.03455 | 0.03117 | 0.28953 | 1.11× | 9.29× | 100.00% | 100.00% |
| small-overlap-256x12-rbf | 0.36492 | 0.29892 | 1.04165 | 1.22× | 3.48× | 70.00% | 70.00% |
| small-separated-256x12-rbf | 0.06660 | 0.05439 | 0.38160 | 1.22× | 7.02× | 100.00% | 100.00% |
| small-overlap-192x48-rbf | 0.37300 | 0.29152 | 1.08074 | 1.28× | 3.71× | 60.00% | 60.00% |
| small-separated-192x48-rbf | 0.14337 | 0.11221 | 0.47583 | 1.28× | 4.24× | 100.00% | 100.00% |
| small-overlap-96x4-rbf | 0.04505 | 0.04347 | 0.34851 | 1.04× | 8.02× | 70.00% | 70.00% |
| small-separated-96x4-rbf | 0.01906 | 0.01662 | 0.27257 | 1.15× | 16.40× | 100.00% | 100.00% |
| small-overlap-160x16-rbf | 0.19300 | 0.16010 | 0.66841 | 1.21× | 4.17× | 65.00% | 65.00% |
| small-separated-160x16-rbf | 0.04528 | 0.03787 | 0.32760 | 1.20× | 8.65× | 100.00% | 100.00% |

## Expanded fit controls

| Fixture | Native 1 | Native 12 | Pure 1 | Pure 12 | Old B/op | New B/op | Old allocs | New allocs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| scorecard-rbf | 1.29× | 1.23× | 1.02× | 0.97× | 1881822 | 315673 | 174 | 133 |
| digits-parity-rbf | 1.39× | 1.21× | 0.97× | 0.96× | 5305406 | 743507 | 1148 | 792 |
| overlap-linear | 1.52× | 1.44× | 1.01× | 1.02× | 1085491 | 86381 | 350 | 41 |
| overlap-poly | 1.36× | 1.31× | 0.82× | 0.99× | 1172816 | 97555 | 374 | 42 |
| digits-parity-linear | 1.25× | 1.30× | 0.97× | 0.96× | 7280952 | 1156346 | 592 | 71 |
| tall-linear | 1.34× | 1.41× | 1.05× | 1.02× | 15751418 | 7326265 | 1183 | 548 |
| noisy-4096-linear | 1.26× | 1.27× | 1.00× | 1.02× | 68102797 | 59629181 | 2112 | 1864 |
| noisy-8192-linear | 1.38× | 1.37× | 0.98× | 1.07× | 69014392 | 60624432 | 1103 | 978 |
| wide-128-rbf | 1.50× | 1.16× | 1.02× | 1.19× | 2863945 | 744724 | 1524 | 1033 |
| wide-257-rbf | 1.36× | 1.21× | 0.99× | 1.07× | 1856874 | 858086 | 1018 | 700 |
| wide-784-rbf | 1.02× | 1.00× | 0.99× | 1.02× | 1856166 | 1855877 | 81 | 80 |
| wide-1025-rbf | 1.04× | 0.99× | 1.01× | 1.01× | 1251726 | 1251495 | 73 | 72 |

## Single-worker purego repeats

Five interleaved 300 ms samples per build in reverse phase order.

| Fixture | Old ms | New ms | Ratio |
|---|---:|---:|---:|
| digits-parity-rbf | 13.1281 | 13.3591 | 0.98× |
| overlap-poly | 1.5343 | 1.4669 | 1.05× |
| digits-parity-linear | 39.6860 | 37.7838 | 1.05× |

## Reproduction

Run in Bash at the repository root with scikit-learn and NumPy installed.

```bash
set -e
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" a00c6d5b3
mkdir "$tmp/before" "$tmp/after"
for tag in '' purego;do
 (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before$tag.test")
done
for tag in '' purego;do
 go test -tags "$tag" -c ./classic -o $tmp/after$tag.test
done
py=python3
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
TMP_SVC="$tmp" PYTHONPATH=testdata "$py" - <<'PY'
from pathlib import Path
import bench_svc_predict as p,json
import os
d=Path(os.environ["TMP_SVC"])
(d/'expanded.json').write_text(json.dumps(p.fixtures(d/'before.test',d),allow_nan=False))
PY
for w in 1 12;do
 "$py" testdata/bench_svc_working_sets.py --current $tmp/after.test --previous $tmp/before.test --workers "$w" --rounds 3 --extended-linear --small-rbf --output $tmp/fit-$w
 for tag in '' purego;do
  for phase in before after;do
   GOMAXPROCS=$w GOAI_SVC_CASES=$tmp/expanded.json GOAI_SVC_OUTPUT=$tmp/$phase $tmp/$phase$tag.test -test.run '^TestSVCWorkingSetReport$'
  done
  diff -qr $tmp/before $tmp/after
  for phase in before after after before before after;do
   echo "$phase"
   GOMAXPROCS=$w GOAI_SVC_CASES=$tmp/expanded.json $tmp/$phase$tag.test -test.run '^$' -test.bench '^BenchmarkSVCWorkingSets$/^(noisy-.*|digits-parity-.*|overlap-linear|overlap-poly|scorecard-rbf|tall-linear|wide-.*-rbf)$' -test.benchmem -test.benchtime=100ms
  done >$tmp/paired$tag-$w.txt
 done
done
for phase in after before before after after before before after after before;do
 echo "$phase"
 GOMAXPROCS=1 GOAI_SVC_CASES=$tmp/expanded.json $tmp/${phase}purego.test -test.run '^$' -test.bench '^BenchmarkSVCWorkingSets$/^(overlap-poly|digits-parity-rbf|digits-parity-linear)$' -test.benchmem -test.benchtime=300ms
done >$tmp/recheck.txt
git worktree remove "$tmp/base"
```
