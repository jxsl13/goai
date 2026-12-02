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

## Requalification after CPU barrier reuse

A profile of 1,024 Softplus calls showed 1,024 allocations of the worker
barrier. [PR #1265](https://github.com/jxsl13/goai/pull/1265) removed that
allocation independently. The coefficient candidate was then rebuilt against
the same scheduler as its scalar control on main at `1bc5e9bf`. The two
binaries had identical benchmark and test sources. Their SHA-256 values were
`6f6be603ce6a20aa690f79b27b817c6b1e52fd034b53f3d39fcc63607ea9e8fe`
(control) and
`3b00b76ba03aed46c2b59b499bc8f9f90d2f2f5b953e1a7e5cb5c779d96c3076`
(candidate).

All 84 invocations completed and the [252 control rows](pool-baseline-controls.csv)
include every measured sample. With 12 threads the three median B/op deltas were
+1, −1 and +3 for SiLU backward, −3, 0 and −1 for Sigmoid, and +2, +2 and +1
for Softplus. Serial byte medians and all integer allocation-count medians
matched. The repeated byte increases veto promotion. The target timing run
was stopped before launch.

The production CPU files and precision tests were restored to main. The
[original V2 source](https://github.com/jxsl13/goai/tree/361955ac35eaada696045f2cf828817b650174ec/backend/cpu)
and the coefficient patch in this directory preserve the candidate for future
investigation. The benchmark and the opt-in allocation diagnostics remain
available on the production scalar baseline.
