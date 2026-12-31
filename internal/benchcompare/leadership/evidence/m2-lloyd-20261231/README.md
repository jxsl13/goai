# K-means with bounded reassignment

Apple M2 Pro, Go 1.27.5 darwin/arm64, scikit-learn 1.9.0, NumPy 2.5.1.
The fixtures draw Gaussian rows around seeded centers and use the first
k samples as the initial centers. All implementations use float64,
one initialization and the same iteration limit. scikit-learn uses
tol=0. GOMAXPROCS controls Go workers. VECLIB_MAXIMUM_THREADS and
threadpoolctl set upper limits on native thread counts.

GoAI retains the original assignment when the previous nearest-neighbor
gap exceeds the movement bound and a rounding allowance. Otherwise
it evaluates every center in index order. The direct path keeps two
float64 values per sample for the squared norm and remaining gap.
It avoids both the full sample-by-center score matrix and the flat input
copy. Short runs, large center counts and some serial or portable shapes
retain the matrix backend.

## Results

Median milliseconds at a 12-worker limit. The two paired columns compare
GoAI builds against 534a5b5cc. The other three columns come from the
separate five-sample external run.

| Samples × features | Centers | Before | After | GoAI external | sklearn Lloyd | sklearn Elkan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8192×2 | 16 | 12.252 | 4.973 | 4.672 | 38.988 | 43.913 |
| 4096×4 | 64 | 3.853 | 2.875 | 2.691 | 15.446 | 22.467 |
| 4000×20 overlapping | 8 | 6.607 | 5.862 | 5.714 | 28.466 | 43.751 |
| 4000×20 separated | 8 | 0.245 | 0.161 | 0.155 | 1.241 | 1.862 |
| 16384×32 | 32 | 35.847 | 23.402 | 22.909 | 42.382 | 121.466 |
| 8192×128 | 8 | 35.725 | 34.133 | 40.943 | 60.326 | 72.300 |

GoAI led both sklearn algorithms on the ten [12-worker fixtures](repeat-12.csv).
The [initial run](comparison-12.csv) was noisy, especially for sklearn
on the plane and overlap fixtures. With [one worker](comparison-1.csv)
sklearn Lloyd led on the many and odd fixtures. The 16384×32 case went
from about 9.1 MB allocated per call to 421 KB.

The exported Go labels and centers matched the corresponding baseline
builds byte for byte. All final centers agreed with both sklearn solvers
within 1.1e-14. Labels agreed in eight cases. At the one- and eight-step
limits GoAI returns the assignments used to compute the last means.
scikit-learn reassigns rows to those means. This produced 1,143 and 150
label differences out of 4,096 rows respectively, with relative inertia
differences of 2.81% and 0.067%. The driver checks the returned Go means
against their assigned rows and reports the label differences.

The paired logs include ten workloads and seven existing geometry cases.
A few control medians rose slightly, including the native single-worker
one-step fit from 0.237 to 0.243 ms and the portable 12-worker tiny case
from 8.88 to 8.98 µs. Paired samples use three runs per build, with
100 ms benchmarks. The external comparisons use three Go samples and
three warmed Python calls, or five each for the repeat.

- [Native paired runs at one worker](paired-1.txt) and [12 workers](paired-12.txt)
- [Portable paired runs at one worker](paired-pure-1.txt) and [12 workers](paired-pure-12.txt)

## Reproduction

```sh
tmp=$(mktemp -d)
git worktree add --detach "$tmp/base" 534a5b5cc
cp classic/lloyd_workload_test.go "$tmp/base/classic/"
for tag in normal purego; do
  (cd "$tmp/base" && go test -tags "$tag" -c ./classic -o "$tmp/before.test")
  go test -tags "$tag" -c ./classic -o "$tmp/after.test"
  for phase in before after; do
    mkdir -p "$tmp/$phase"
    GOAI_LLOYD_DIR="$tmp/$phase" "$tmp/$phase.test" -test.run '^TestExportLloyd$'
  done
  diff -qr "$tmp/before" "$tmp/after"
  for w in 1 12; do
    for phase in before after after before before after; do
      echo "$phase"
      GOMAXPROCS=$w "$tmp/$phase.test" -test.run '^$' -test.bench '^BenchmarkLloyd(Workload|Geometry)$' -test.benchmem -test.benchtime=100ms
    done
    if [ "$tag" = normal ]; then
      VECLIB_MAXIMUM_THREADS=$w python3 internal/benchcompare/lloyd_compare.py "$tmp/after.test" --workers "$w"
    fi
  done
  if [ "$tag" = normal ]; then
    VECLIB_MAXIMUM_THREADS=12 python3 internal/benchcompare/lloyd_compare.py "$tmp/after.test" --workers 12 --rounds 5
  fi
done
rm "$tmp/base/classic/lloyd_workload_test.go"
git worktree remove "$tmp/base"
```
