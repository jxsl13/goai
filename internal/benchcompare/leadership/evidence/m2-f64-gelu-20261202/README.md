# ARM64 GELU allocation controls, 2026-12-02

This candidate groups the vector polynomial coefficients into contiguous tables
and uses ordered bounds checks for the finite input domain. The full scalar and
vector formulas, activation shapes, and output allocation policy are unchanged.
The source diff is in [coefficient-candidate.patch](coefficient-candidate.patch).
Apply it to the PR’s V2 source with `git apply --unidiff-zero`.
The focused numerical tests passed on the physical Apple M2 Pro with Go 1.27.4.

The candidate failed the existing allocation gate. For the parallel SiLU
backward control, the three median changes were −2, +4 and +1 B/op. Two of
three campaigns increased, with the same integer allocations/op. The fixed
workloads are independent of GELU. This experiment does not identify which
allocation caused the change.

| Control at GOMAXPROCS 12 | Campaign 1 Δ B/op | Campaign 2 Δ B/op | Campaign 3 Δ B/op |
|---|---:|---:|---:|
| SiLU backward, 256K | −2 | +4 | +1 |
| Sigmoid, 64K | −1 | −1 | −1 |
| Softplus, 256K | −2 | −1 | +1 |

All serial median byte deltas were zero. The [252 numeric rows](controls.csv)
cover the 84 measured invocations in original order. Each campaign used seven
alternating pairs at one and twelve Go threads with the original one-second
control runner and untimed process warmups. The builds used the same benchmark
and diagnostic sources, CGO disabled and GOEXPERIMENT=simd. Both binaries
omitted the candidate-specific leaf tests from measurement.

The control executable SHA-256 was
`c946ceb9d339800f6fe80adf57d70e50bb1cbc2a26ae195d9eb5f0a5bdace376`.
The candidate executable SHA-256 was
`abfc29b340936be7381349b43f119007cdf7117f1defee2aedcc2810c27881cb`.
The target timing campaign was stopped before launch following the control
rejection. The process did not resample any comparison.
