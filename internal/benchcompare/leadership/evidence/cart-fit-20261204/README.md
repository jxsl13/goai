# Exact decision-tree fitting

The historical 4,000-row classification fit took 1.308 ms on eight M2 Pro workers. The previous GoAI build took 1.989 ms and scikit-learn 1.9.1 took 15.343 ms. Both Go revisions produced the same tree and correctly classified 511 of 512 held-out rows. scikit-learn correctly classified 512. [Timings and paired launch orders](timings.csv) · [Held-out scores and model hashes](quality.csv)

## Fit times by dataset

Each figure is a median in milliseconds over 30 fresh fits per engine. The table uses eight M2 Pro workers. The classification score is held-out accuracy. The diabetes regression score is held-out root mean squared error in target units.

| Fixture | Train × features | Previous Go | Current Go | scikit-learn | Go score | scikit-learn score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| historical | 4000 × 20 | 1.989 | 1.308 | 15.343 | 0.998 | 1.000 |
| digits | 1347 × 64 | 3.866 | 2.862 | 9.217 | 0.829 | 0.820 |
| wine | 133 × 13 | 0.087 | 0.078 | 0.508 | 0.978 | 0.956 |
| breast-cancer | 426 × 30 | 0.575 | 0.520 | 2.955 | 0.930 | 0.923 |
| digits-entropy | 1347 × 64 | 3.944 | 2.872 | 10.278 | 0.824 | 0.840 |
| diabetes | 331 × 10 | 0.401 | 0.342 | 1.029 | 75.573 | 75.938 |
| separated | 4000 × 20 | 4.208 | 3.339 | 42.955 | 0.978 | 0.973 |
| overlap | 4000 × 20 | 6.610 | 4.802 | 41.461 | 0.637 | 0.640 |
| wide | 8192 × 64 | 35.104 | 24.753 | 297.238 | 0.626 | 0.625 |
| narrow | 3276 × 4 | 1.388 | 1.152 | 7.172 | 0.702 | 0.704 |

## Worker counts and architectures

| Host | Workers | Faster than previous (of 10) | Faster than scikit-learn (of 10) | Wide Go ms | Wide scikit-learn ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M2 Pro | 1 | 10 | 10 | 38.827 | 296.997 |
| Apple M2 Pro | 4 | 10 | 10 | 24.689 | 297.255 |
| Apple M2 Pro | 8 | 10 | 10 | 24.753 | 297.238 |
| Apple M2 Pro | 12 | 10 | 10 | 24.567 | 297.000 |
| Intel(R) Xeon(R) 6975P-C | 1 | 10 | 10 | 58.017 | 328.999 |
| Intel(R) Xeon(R) 6975P-C | 4 | 9 | 10 | 70.083 | 328.643 |
| Neoverse-N2 | 1 | 10 | 10 | 69.697 | 319.737 |
| Neoverse-N2 | 4 | 10 | 10 | 45.849 | 319.883 |

The following fits had a higher median on the current revision. The final column counts launch orders in which the current revision finished first.

| Host | Workers | Fixture | Previous ms | Current ms | Faster orders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Intel(R) Xeon(R) 6975P-C | 4 | separated | 8.163 | 8.431 | 2/6 |

## Allocation and split behavior

The Go builder orders independent feature columns concurrently. The partition forms both child ranges in their existing feature order. It reads a byte of split membership per row and advances the corresponding write position. Small trees use one set of scratch buffers. Worker buffers used by presorting are available to later child splits. [Implementation](../../../../../classic/tree.go)

The following allocation measurements use the existing unlimited-depth BenchmarkTreeFit on M2 Pro. That benchmark has 4,000 synthetic rows and 20 features. Each cell summarizes 18 observations, with eight fits per observation. [Allocation samples](m2-allocations.csv)

| Workers | Previous KiB/fit | Previous allocations | Current KiB/fit | Current allocations |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1135.0 | 1105 | 1007.1 | 1101 |
| 4 | 1336.2 | 1360 | 1399.4 | 1362 |
| 8 | 1598.2 | 1519 | 1663.4 | 1524 |
| 12 | 1860.6 | 1678 | 1924.5 | 1680 |

## Reproduction

The portable Go builds used Go 1.27.4 with cgo disabled. All three engines construct a new estimator and fit a depth-12 tree to the same float64 feature rows in each timed sample. Array loading and held-out predictions are outside the timed interval. scikit-learn performs its usual input conversion inside fit. Each benchmark process warms its estimator first. The comparison uses all six launch orders and five timed fits per engine in each order. The Go worker hashes every tree node and checks every held-out prediction against the preceding revision. [Fit worker](../../../../../classic/tree_fit_compare_test.go) · [Fixtures and timing harness](../../../../../testdata/bench_cart_fit.py)

The historical training set reproduces the first 4,000 rows of the earlier GoAI fit benchmark. The remaining rows form its held-out set. The other fixtures use fixed train/test splits and seeds. The fixture hashes match across all three engines within each host. Some generated float64 fixtures have different hashes between hosts. Each speed comparison uses timings from the same host. Both Go revisions use the same split scoring and tie behavior. The tables report each engine’s held-out score independently. [M2 Pro environment](m2-host.txt) · [Linux x86 environment](x86-host.txt) · [Linux Arm environment](arm-host.txt) · [Linux qualification](https://github.com/jxsl13/goai/actions/runs/47406541199) · [Raw timings](samples.csv)
