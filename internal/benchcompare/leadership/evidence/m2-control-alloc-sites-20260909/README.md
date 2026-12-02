# Allocation-site capture and analysis

The guarded CPU test records allocation profiles around a fixed Softplus workload. The analyzer compares raw allocation keys, classifies calling stacks and retains checked integer deltas. The Ruby tests use synthetic inputs and cover invalid and inconsistent records.

Retained materials include [analysis-schema.md](analysis-schema.md), [analyze_sites.rb](analyze_sites.rb), [analyze_sites_test.rb](analyze_sites_test.rb), [execution-prerequisites.md](execution-prerequisites.md), [independent_verify_test.rb](independent_verify_test.rb), [protocol.md](protocol.md), [schema.md](schema.md).

The [original public qualification record](https://github.com/jxsl13/goai/tree/ea896e1f16417a9e14d0999cdd403eabb30176e2/internal/benchcompare/leadership/evidence/m2-control-alloc-sites-20260909) preserves the historical reports, commands and full captures.
