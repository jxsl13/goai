# Second ARM64 F64 GELU candidate

A uniform-small-pair shortcut removed the small-input slowdown. All 24 large public target measurements improved by 2.06–3.92×. The parallel Softplus control increased by 2, 3 and 2 B/op, and the SiLU backward control increased in two campaigns. The candidate failed the unchanged allocation gate.

Retained materials include [analysis.csv](analysis.csv), [analyze.rb](analyze.rb).

The [original public qualification record](https://github.com/jxsl13/goai/tree/ea896e1f16417a9e14d0999cdd403eabb30176e2/internal/benchcompare/leadership/evidence/m2-f64-gelu-neon-v2-20260909) preserves the historical reports, commands and full captures.
