# M2 perfscan investigation

The September sweep identified bounds checks in autograd ReLU backward. The compiler diagnostics established a source-level optimization opportunity. Separate qualification on main recorded the result of the later experiment.

The [original public qualification record](https://github.com/jxsl13/goai/tree/ea896e1f16417a9e14d0999cdd403eabb30176e2/internal/benchcompare/leadership/evidence/perfscan-m2-triage-20260910) preserves the historical reports, commands and full captures.
