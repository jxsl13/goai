# Leave-one-out predictions

Leave-one-out validation predicts every row with a model fitted to all the
others. scikit-learn's `cross_val_predict` with `LeaveOneOut` refits the model
for each row. `LinearRegression.LeaveOneOut` and `GaussianNB.LeaveOneOut` get the
same predictions from one pass over the data.

This ran on an Apple M2 Pro with Go 1.27.5 darwin/arm64, Python 3.14.7,
scikit-learn 1.9.0 and NumPy 2.5.1.

## One worker

Milliseconds for all predictions. scikit-learn ran with
`n_jobs=1` and its default BLAS threads, GoAI with `GOMAXPROCS=1`.

| Model | Rows × features | scikit-learn | GoAI | Ratio |
|---|---:|---:|---:|---:|
| Linear regression | 256 × 8 | 93.4 | 0.0237 | 3,900× |
| Linear regression | 1,024 × 20 | 665.9 | 0.333 | 2,000× |
| Linear regression | 4,096 × 20 | 7,874.6 | 1.440 | 5,500× |
| Linear regression | 1,024 × 100 | 3,739.8 | 3.365 | 1,100× |
| Gaussian naive Bayes | 256 × 8 | 114.6 | 0.0418 | 2,700× |
| Gaussian naive Bayes | 1,024 × 20 | 627.8 | 0.319 | 2,000× |
| Gaussian naive Bayes | 4,096 × 20 | 3,472.9 | 1.263 | 2,700× |
| Gaussian naive Bayes | 1,024 × 100 | 720.1 | 1.368 | 530× |

In both tables GoAI's times are medians over six processes, each started after
a scikit-learn run. scikit-learn's are medians over three processes, except for
six in the shortcut below. Each process reports its own median.

## Twelve workers

scikit-learn ran with `n_jobs=12`, GoAI with `GOMAXPROCS=12`.

| Model | Rows × features | scikit-learn | GoAI | Ratio |
|---|---:|---:|---:|---:|
| Linear regression | 256 × 8 | 51.7 | 0.0228 | 2,300× |
| Linear regression | 1,024 × 20 | 162.6 | 0.273 | 590× |
| Linear regression | 4,096 × 20 | 1,121.5 | 1.236 | 910× |
| Linear regression | 1,024 × 100 | 681.0 | 2.143 | 320× |
| Gaussian naive Bayes | 256 × 8 | 52.9 | 0.0406 | 1,300× |
| Gaussian naive Bayes | 1,024 × 20 | 142.5 | 0.130 | 1,100× |
| Gaussian naive Bayes | 4,096 × 20 | 798.5 | 0.378 | 2,100× |
| Gaussian naive Bayes | 1,024 × 100 | 227.6 | 0.403 | 560× |

## scikit-learn's own shortcut

The gain comes from not refitting, and for linear models scikit-learn can avoid
that too. `RidgeCV` has a closed form for a positive penalty. With a penalty of
1e-9 it took 0.27, 0.38, 0.63 and 1.29 ms on the four datasets. It was slower than
single-threaded GoAI on the first two and 2.3× and 2.6× faster on the others. Those
runs time the fit with stored validation results and no step that compares them.
GoAI factors the features by Householder QR, which keeps more digits for
ill-conditioned features. scikit-learn has no such shortcut for naive Bayes.

## Checks

- All 6,400 naive Bayes labels equal scikit-learn's, and all regression
  predictions agree within 1e-9. The comparison fails otherwise.
- Go tests compare both methods with real refits, including rows with a high
  leverage, outliers that hide the spread of the other rows, and classes that
  disappear with their only row.
- Regression reports an error for collinear features, as `Fit` does.
  scikit-learn returns the minimum-norm solution.

## Limits

Other jobs kept the machine busy, with a one-minute load between 13 and 26 at
the start of the rounds. The ranges are wide: GoAI's slowest regression runs took
about twice the median, and its slowest 12-worker naive Bayes runs up to 3.4×.

## Reproduce

```bash
python internal/benchcompare/loo_compare.py
```

`LOO_JOBS=12` sets scikit-learn's workers. [Raw output](runs.txt).
