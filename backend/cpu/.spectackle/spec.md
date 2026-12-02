---
schema: v1
prefix: CPU
---

## CPU-002
WHERE the f32-native GEMM path under the SIMD experiment build, the cpu backend SHALL be compared against the f64 reference at rel 2e-3 and abs 1e-4 rather than at tolerance 0.

Rationale: This path accumulates in f32, so it amends the general f64-accumulation rule; observed maximum deviation is about 1e-4 for K up to 128. The default build keeps scalar f64 accumulation and stays bit-exact, f64 is bit-exact in both builds, and convolution through the banded GEMM is untouched. Migrated from the worker spec Iw4 and ADR-01KYCZF2W8F3GS2X0410JSHPKZ.

## intent
- R-01KZ15RPY3E9DT1W3ZXXGDA8Q8 Round T1060: masked-MHA mixed-dtype panic fixed; the check for that class drafted and withheld: Consumed: the mixed-dtype panic fixed on both arms with a reference-parity gate, and the check for the class withheld with its two noise sources diagnosed (a guard split across an enclosing type switch, and outputs allocated from an input dtype). Also records that the same class of bug is invisible to CI because the only test reaching it is skipped under -short.
- T-01KYJQ7822FVBBKJV7F9T08ZAK Enable the f32 norm fast path on arm64 — RMSNorm/LayerNorm currently normalize through a per-element f64 round trip: Implemented M2-first arm64 SIMD acceleration for F32 RMSNorm and LayerNorm forward paths using concrete F32 drivers and 16-lane NEON normalize/write kernels. F64 reductions remain unchanged and F32 backward remains on the prior path. Three paired M2 campaigns across complete 512x1024 and 512x4096 operators delivered 1.291x-1.540x median speedups (22.54%-35.07% time reduction); all second and third [body truncated at tombstone retention cap]
- T-01KYJQ3QB2EMCR0T09D7XA4TEX Vectorize rowMaxF32 and scaleRowF32 on arm64 — two of every softmax's three passes are scalar: Shipped M2 arm64 SIMD acceleration for the three F32 softmax row primitives: rowMax now uses 16-lane FMAXNM accumulation, scale uses 16-lane FMUL, and axpb uses 16-lane FMLA, each with scalar tails. rowMax repairs signed zero by selecting the first zero when the numeric maximum is zero, preserving ordered scalar semantics while still skipping NaNs. Non-arm64 SIMD targets and F64 behavior remain un [body truncated at tombstone retention cap]
- T-01KYJQ3PXEFMW9RAY47HDFTM18 Give gemmF64Band a NEON kernel and move its accumulators out of memory: Archived after PR #1126 completed its first full 15-of-15 CI matrix successfully at head 2dce0d08e830b9fb0b9d8bff4bd1cef6a4114041. Local validation, benchmark evidence, rejection attribution, final assembly inspection, code anchors, perfscan issues 792 and 793, and the operation-level redesign rationale are recorded. The implementation retains 1.649x to 2.471x direct GEMM gains and 2.04x to 2.38x [body truncated at tombstone retention cap]
- T-01M0J2XM0TF8HSNP6JBFT68C3Y Route the GEMM band oracle across amd64 SIMD build tags: validated pass by codex-root-ci-validator diff 671dcfe7a86c — Validated pass by codex-root-ci-validator. Archived after PR #1129 first corrected CI matrix passed 15/15 at exact head 42d26b68f20991336c7eded0016653eefa151d86. Commit 45e1ada5 adds mutually exclusive test-only GEMM band oracle adapters: default builds call gemmF64Band and gemmF32Band, while amd64 goexperiment.simd calls the existing [body truncated at tombstone retention cap]
- T-01M0J5KPW5EFY8TM91JY3WZFD2 Sweep ARM64 four-row-aligned MHA forward bands: validated pass by codex-root-mha-evidence-validator diff 2088c3a48efe :: PASS: exact ARM64 SIMD and default binaries pass; full SIMD race passes; vet and cross-builds pass; the digest is exact and non-vacuous; three alternating campaigns show 23.90-40.88% gains with p<0.001 and neutral decode; pprof removes the scalar remainder; steady-state allocations remain nine; build tags isolate the implemen [body truncated at tombstone retention cap]
- P-01M0J5GFQJET5VFRAN479DTRES Align ARM64 F32 MHA forward bands to the four-row NEON tile: Completed by archived task T-01M0J5KPW5EFY and benchmark ledger M-01M0J76R3QECK. PR #1130 first matrix run 32486219596 passed 15/15 at head dcfe37bc89e1dd92e780fb2f998636ca2c6b675e. Apple ARM64 SIMD now uses a 32-row NEON-aligned MHA forward grain with 23.90-40.88% measured gains, neutral decode, exact semantics, stable steady-state allocations, and default 30-row preservation elsewhere.
- T-01M0P7SGJ9E3V9RKHJ1ESXH857 Simplify and gate the exact ARM64 F32 Abs kernel: Go 1.27.0 changed the scalar F32 Abs oracle observed by the ARM64 exactness test: signaling-NaN payloads now retain the quiet bit instead of being forced quiet. Replaced the NEON NaN compare/mask/OR sequence with sign-bit clearing only, added explicit all-length and in-place bit tests, and added a preallocated leaf benchmark. The complete backend/cpu test binary and Linux AMD64 cross-compile pass. [body truncated at tombstone retention cap]
- P-01M0P7RV5HFDSSRMC0MDQQJTJ2 Restore Go 1.26 exact ARM64 F32 Abs semantics: Shipped the Go 1.27 ARM64 F32 Abs semantic correction and kernel simplification. The exact output is inputBits AND 0x7fffffff for finite values, infinities, signaling NaNs, and quiet NaNs. The M2 leaf wins 1.518x at 2048 elements, larger controls remain at least 0.993x, allocations stay zero, and the changed backend/cpu package is green. Reproducible evidence and the perfscan follow-up are recorde [body truncated at tombstone retention cap]
- T-01M0P8NQ57E4JSBEDA31381MD7 Split exact ARM64 Abs kernels by Go release: Cross-toolchain probes proved Go 1.26.6 maps signaling NaN 0x7f800001 to 0x7fc00001 while Go 1.27.0 preserves 0x7f800001. Added release-tagged ARM64 assembly: Go 1.26 retains the incumbent 32-line NaN-quieting kernel unchanged; Go 1.27 and newer select the measured 16-line sign-clear kernel. Restored tests to the scalar math.Abs oracle. Edge, tail, unaligned, and in-place tests plus the complete b [body truncated at tombstone retention cap]
- P-01M0P8N6D6EEWAEKVACVNS21M6 Preserve version-specific ARM64 F32 Abs semantics: Published a release-aware ARM64 Abs design: preserve Go 1.26 exact signaling-NaN quieting and apply the 1.518x Go 1.27 sign-clear leaf only where the scalar oracle changed. Both supported toolchains pass full backend/cpu validation and AMD64 cross-compilation. The exact behavior, assembly attribution, statistical controls, and perfscan follow-up are durable in internal/benchcompare/leadership/evid [body truncated at tombstone retention cap]
- P-01M0TYHVNWF91A29YTTFVS98ZT Interleave exact CPU MoECombine output accumulators: Consumed by archived task T-01M0TYMJGMFMQ. The measured four-output exact interleave shipped with 1.4387x to 2.0359x M2 gains across six cells, unchanged allocation counts, full numerical gates, and perfscan issues #906 and #907; width 8 was rejected by high-expert F64 measurements.
- R-01M236QP4YEFDABMQ07MC43EHH Establish the M2 F64 GELU vectorization gate after the Go 1.27.1 rebuild: Consumed by P-01M237J19FFE5 and T-01M237QTE7E8E plus three SCALAR-F64-GELU-DIRECT contracts. Retained 36 unchanged baseline records in internal/benchcompare/leadership/evidence/m2-f64-gelu-direct-20260909/baseline.txt: backward262144 medians3954529ns/GMP1 and800383ns/GMP12; forward256x2048 medians5267461ns and961250ns. Go1.27.1 ARM64 SIMD CGO0, same runtime source137b3355 as merged06993c9e, frozen [body truncated at tombstone retention cap]
- P-01M237J19FFE5SYSTMV3442H6H Measure direct-call scalar F64 GELU backward before a wider SIMD redesign: Measurement objective complete with rejected child T-01M237QTE7E8E; no production runtime change survives. ResearchR-01M236QP4YEFD consumed. Retained common benchmark harness, stronger exact GELU oracles, all168 alternatingrecords and36initialbaseline records, pre-rewrite one-ULP failures, full stats and reproduction under internal/benchcompare/leadership/evidence/m2-f64-gelu-direct-20260909. Thre [body truncated at tombstone retention cap]
- R-01M23Q8QJDE3Y878N2CZBNPAWJ Diagnose repeated parallel control allocation-byte movement without rescoring rejected GELU V2: Consumed by T-01M23QYMYVE0M and retained allocation-research.txt at050ebf55. Unchanged control source plus Go1.27.1 process-wide integer allocation accounting suggests diagnostic need, not causal proof or V2 waiver. New reviewed task captures exact fixed1024 totals with identical-old control and matchedoldV2; original measurements and rejection immutable.
- T-01M23QYMYVE0MSHXZMCARBFDN2 Capture exact fixed-count control allocation totals with identical-binary negative controls: validated pass by allocdiag-data-verifier no attributed diff (15c26bbed646 binds the target list, not code) :: Diagnostic evidence PASS only. Serving validation pack says source none/absent; actual committed source166fc8eb, complete implementation/matched-build raw proof and fresh independent data report were manually inspected. Initial analyzer zero-total mismatch corrected with retained FAIL+sup [body truncated at tombstone retention cap]
- T-01M24137G7EHMASPJH0JA8ZZKS Implement guarded raw Softplus allocation-site capture with exact artifact schema: validated pass by root no attributed diff (7365208428e0 binds the target list, not code) :: [evidence] Pack source diff is absent because code was committed. Root reviewed the exact f6ea1353 implementation and 3eb438b28dd0ac68a469848d5b3d72ab7ca305ea three-line fix, matching source SHA b6583b360128ba53ef87f71bff0b705dbdb549e1de78a5115774aeab14017352. [correctness] Explicit KeepAlive for both fixed [body truncated at tombstone retention cap]

## FANOUT-SIZING-PAYS-ONLY-AT-HIGH-CALL-FREQUENCY-001
IF a fan-out helper serves large operations called a few times rather than small ones called thousands of times, THEN the work-sizing transform of SIZE-THE-FANOUT-TO-THE-WORK-001 SHALL not be applied, because it measures neutral there and neutral is not a reason to add a knob.

Rationale: The transform that won on the quantized decode matmul - minus 4.1 percent wall and minus 27 percent system CPU - was applied to the two nn fan-out helpers and measured FLAT across three benchmarks with CPU flat too: HQQuantize 91.2 to 90.3 ms, KAN_256x256 11.99 to 11.91, TPAForward_1024 55.9 to 54.2, user CPU 25.7 to 26.1 s on both arms. Not shipped. What made decode different is CALL FREQUENCY AT NEAR-GATE WORK: thousands of calls per generation, each just above the threshold, so the wakeups dominated. MEASUREMENT DISCIPLINE MATTERS HERE MORE THAN USUAL: a first run at 10 iterations read as a 6 percent REGRESSION on one cell, and 20 iterations showed it was noise - separate the arms before believing either sign. TWO FURTHER NEGATIVES from the same round. The cpu backends worker pool ALREADY sizes itself, which is why perfscan PS3061 does not list it, and raising its per-worker floor made decode monotonically worse - 522, 529, 542 ms at 1<<15, 1<<16, 1<<17 - so its constants are at their optimum and should not be touched. And after the gguf fix, a decode profile still shows 92 percent of samples in pthread_cond_signal and pthread_cond_wait, but the wakeup path is runtime.startm, the Go schedulers own thread starting, not the pools barrier: the remaining lever on decode is FEWER AND LARGER OPERATIONS - kernel fusion - not more tuning of the existing helpers.

## AN-OP-WITH-NO-OPTIMIZED-KERNEL-IS-A-STANDING-GAP-001
WHEN an operation is registered in the reference backend and in no optimized one, the maintainer SHALL treat it as a standing performance gap, rank it by caller hotness, and gate any new kernel bit-for-bit against the reference rather than to a tolerance.

Rationale: OpCholesky had no cpu kernel at all, so every caller on the default backend ran the correctness implementation. A cpu kernel with ref arithmetic line for line, taking FOUR ROWS PER PASS so the pivot row is loaded once and four independent accumulator chains run instead of one, measured 21.1 to 7.0 ms at n=512, a 3.0x, with allocations 6 to 5 and bit-exact agreement with ref in both F64 and F32 across five sizes straddling the fan-out gate. THE FIRST ATTEMPT WAS SLOWER THAN REF. Fanning out the row update is the classical-factorization shape PS3040 describes and it lost, 24.1 ms against 22.0 with allocations going 6 to 878, because there are n columns and the fork is paid once per column for a row update that shrinks as the factorization proceeds. Arithmetic, not parallelism, was the lever - and that is now the second measurement saying so for this loop shape. GATE BIT-FOR-BIT, NOT TO A TOLERANCE: a tolerance test passes a blocked or reassociated version too, and once one kernel disagrees every cross-backend golden silently becomes a tolerance test. F32 is computed in float64 exactly as ref does and rounded once on the way out so the two agree in both dtypes rather than only in F64. Encoded as perfscan PS3062, which found 26 such ops tree-wide including OpTranspose, OpConcat, OpEmbed, OpSVD, OpEigh, OpQR and OpSolveSPD. NOTE THE MEASUREMENT TRAP: the existing logdet backward benchmark pins itself to the reference backend on purpose, so it does not move when a cpu kernel appears - a new benchmark on the default backend was needed to see this at all.

## BELOW-GATE-ARM-TESTS-THE-WORK-PER-WORKER-001
WHEN a kernel routes small inputs through a fan-out helper that would run them inline anyway, the kernel SHALL test the work against 2x the helpers PER-WORKER floor, not against its on/off threshold, and call the band body directly below that.

Rationale: Measured on the new cpu transpose kernel. The 512 by 64 shape - one attention heads K matrix, so the most common transpose in the tree - has exactly 32768 elements, which sits ON the backends parThreshold. The helper therefore considered splitting, computed one worker from the per-worker floor, and ran the body inline; the kernel had already paid for the closure, which escapes and is a heap allocation on every call. That alone made the new kernel 10 percent SLOWER than the reference it replaced, 26.0 against 23.6 microseconds, with 5 allocations against 4. Testing m times n against twice the per-worker floor and calling the band directly below it brought the small shape back to parity, 23.0 against 22.96 microseconds and 4 allocations, while keeping 1024 by 768 at 233 against 525 microseconds, a 2.2x. THE THRESHOLD AND THE PER-WORKER FLOOR ANSWER DIFFERENT QUESTIONS: the first says whether splitting is worth considering, the second says how many workers the work can actually feed, and only the second predicts whether the fan-out will happen. Folded into the PS3040 guidance beside the existing plain-duplicated-loop note.

## THE-WORKER-POOL-IS-CLOSED-AS-A-TUNING-TARGET-001
IF a profile shows most samples in the worker pools barrier, THEN the reader SHALL not sweep the pool constants again, because all four have been swept with controls and none pays.

Rationale: Four constants measured across three rounds, each with an unrelated control benchmark. The per-worker work floor: raising it made quantized decode monotonically worse, 522, 529 and 542 ms at 1<<15, 1<<16 and 1<<17. The dense-regime work ceiling: widening it 16-fold bought a batched ViT forward 6 percent at best and moved Swin and the nn controls not at all. The dense-regime time gap: widening it cost Swin 79 percent and the multi-token-attention forward 16 percent. Forcing every operation into the dense regime read as minus 12 percent on Swin twice and then produced a 2.5x outlier on ViT, which is what the pools own comment predicts - capping off the efficiency cluster was measured at plus 20 to 34 percent on bandwidth-bound elementwise ops. WHAT THE PROFILE ACTUALLY SAYS IS NOT A TUNING PROBLEM. A batched ViT forward burns 11.1x CPU to deliver 3.86x of speedup, with 82 percent of its samples in pthread_cond_wait and pthread_cond_signal against 7.8 percent in the GEMM. That is the same shape quantized decode showed, where the wakeup path resolves to runtime.startm rather than to the pools own barrier logic. The remaining lever is FEWER AND LARGER OPERATIONS - kernel fusion - and no constant in the pool reaches it. Folded into the PS3061 guidance so the next reader of that check does not start the sweep over.

## AN-UNBENCHMARKED-CROSSOVER-IS-NOT-A-TUNING-OPPORTUNITY-001
IF a size gate switches implementations at a value no benchmark in the repository runs near, THEN the that constant SHALL not be treated as tunable until a cell exists in its crossover region, because nothing can measure whether moving it helps or hurts.

Rationale: Found while working the PS3070 candidate list. mhaGemmMinSeq is 16 and gates the gemm-routed attention path in both the forward and the backward, which have genuinely different cost profiles - two matmuls per head against five - so it is a textbook shared-threshold split. Every MHA benchmark in the repository runs at sequence length 512 or 1024, thirty to sixty times the gate, so no measurement distinguishes any value of it and the split would be speculation. The decode path, which is the one that could be near the gate, has a query length of ONE and takes the scalar arm regardless. THE OTHER PS3070 CANDIDATE IS A DIFFERENT FALSE POSITIVE and is recorded with it: geluGradPdfMin is an underflow floor reused on two quantities, a correctness bound rather than a knob, and splitting it would buy nothing and risk the invariant. Both triage questions - is it a knob at all, is the crossover benchmarked - are now in the checks own message, because between them they account for every candidate it found in this repository. A scan-rule candidate list is a list of SHAPES, and the shape is not the finding.

## ARM64-EXACT-RELU-001 {applies: go:cpu.reluKernelCPU,go:cpu.reluF32,go:cpu.reluF32BlocksNeon,asm:cpu.reluF32BlocksNeon}
WHEN F32 ReLU executes on arm64, the CPU backend SHALL use ordered comparison and select so positive values retain bits while negatives, NaNs, and both zero signs become +0.

## ARM64-EXACT-ABS-001 {applies: go:cpu.absF32,asm:cpu.absF32BlocksNeon,go:cpu.TestAbsF32Arm64ExactAllLengths,go:cpu.TestAbsF32Arm64ExactInPlace}
WHEN F32 Abs executes on arm64, the CPU backend SHALL match every output bit from float32(math.Abs(float64(x))) under the active supported Go toolchain.

Rationale: M2 emits FCVT F32-to-F64, FABS, then FCVT F64-to-F32 for the incumbent expression. Raw-bit probes show that this clears signs and quiets signaling NaNs while preserving payloads; a plain vector FABS or sign mask would change the contract.

## ARM64-EXACT-NEG-001 {applies: go:cpu.negKernelCPU}
WHEN F32 Neg executes on arm64, the CPU backend SHALL toggle only bit 31 of every input lane so outputBits equals inputBits XOR 0x80000000 for all elements.

## ARM64-EXACT-NEG-PERF-001 {applies: go:cpu.negKernelCPU}
WHEN an arm64 F32 Neg kernel is promoted, the benchmark gate SHALL require at least 1.10x median complete-operation speedup in every target cell across 3 paired count-7 campaigns.

## ARM64-F32-NORM-PERF-001
WHEN three independent paired count-seven Apple M2 Pro campaigns measure 512x1024 and 512x4096 forward cells, the arm64 SIMD F32 LayerNorm and RMSNorm forward normalization SHALL retain the candidate only when every complete-operation median is at least 1.25x the exact baseline.

## ARM64-F32-NORM-NUMERICS-001
WHEN parity tests cover finite, nonfinite, tail-width, and input-immutability cases, the arm64 SIMD F32 norm forward path SHALL match nonfinite classes, preserve inputs, and stay within the documented rtol 5e-5.

## ARM64-F32-NORM-SCOPE-001
WHEN the target is not an arm64 goexperiment.simd forward build or the operation is F64 or backward, the F32 norm fast-path selection SHALL preserve the existing implementation and behavior without selecting the new NEON normalize kernels.

## DTYPE-FAST-PATH-ISOLATES-GENERIC-INSTANTIATIONS-001
WHEN a dtype-specific SIMD arm is added to a generic numeric driver, the Go implementation SHALL isolate it in a concrete driver and prove with go tool objdump that non-target stack-frame and instruction-count increases are both 0.

## ARM64-F32-SOFTMAX-PASS-PERF-001
WHEN three paired count-seven M2 Pro campaigns measure F32 softmax at 512x512, 2048x2048, 32x2048, 1x32000, and 4x32000, the arm64 SIMD row passes SHALL retain only if every complete-operation median is at least 1.25x baseline.

Rationale: Require broad end-to-end leverage across attention and LLM-logit shapes, not merely faster helper microbenchmarks.

## ARM64-F32-SOFTMAX-PASS-NUMERICS-001
WHEN direct parity exercises tail widths, finite values, NaNs, infinities, and signed zeros, the arm64 SIMD row passes SHALL preserve rowMaxF32 input and match scalar result bits for rowMaxF32, scaleRowF32, and axpbRowF32.

Rationale: Vector maxNum changes mixed signed-zero ties unless the driver repairs scalar first-match semantics; tails and nonfinite behavior must remain exact.

## ARM64-F32-SOFTMAX-PASS-SCOPE-001
WHEN the target is not arm64 goexperiment.simd or the softmax dtype is F64, the softmax row-pass dispatch SHALL preserve the existing implementation and behavior without reaching the new NEON helpers.

Rationale: Keep the optimization architecture-, experiment-, and dtype-specific with a portable scalar fallback.

## SIMD-MAXNUM-PRESERVES-FIRST-ZERO-001
WHEN vector maxNum replaces an ordered scalar max reduction, the SIMD reduction SHALL skip NaNs identically and repair a zero result to the first scalar zero sign.

Rationale: IEEE maximumNumber selects +0 for mixed zero signs, while ordered greater-than preserves the sign of the first zero maximum.

## ARM64-F64-GEMM-BAND-PERF-001 {applies: go:cpu.gemmF64Full,go:cpu.packBPanelsF64,go:cpu.gemmF64Tile4x8Neon,asm:cpu.gemmF64Tile4x8Neon}
WHEN three paired count-seven M2 Pro campaigns measure the target cells, the benchmark gate SHALL retain the kernel only if every dense direct median is at least 1.25x baseline and ragged performance has no statistically significant regression.

Rationale: Target cells are direct F64 GEMM 512x512x512, 1024x1024x1024, 512x2048x2048, and ragged 511x513x515. Complete F64 MatMul, Conv2D, and Conv2DBackward consumers must also be reported.

## ARM64-F64-GEMM-BAND-NUMERICS-001 {applies: go:cpu.gemmF64Full,go:cpu.gemmF64Tile4x8Neon,asm:cpu.gemmF64Tile4x8Neon,go:cpu.gemmF64FourRowTail,go:cpu.gemmF64BandPortable}
WHEN parity covers every row and column residue, finite values, nonfinite values, and nonzero destination matrices, the arm64 SIMD F64 band kernel SHALL match the prior gemmF64Band result bits and preserve ordered C plus-equals accumulation.

Rationale: The p reduction order remains ascending and unchanged. Vectorization may span only independent columns. FMLA is required to match the scalar arm64 FMADDD contraction.

## ARM64-F64-GEMM-BAND-SCOPE-001 {applies: go:cpu.matmulKernel,go:cpu.gemmF64Full,go:cpu.gemmF64Full~2,go:cpu.gemmF64BandPortable}
WHEN the build is not arm64 with goexperiment.simd or the operation uses F32, the GEMM selector SHALL preserve the existing implementation and numerical behavior without selecting the new F64 NEON tile.

Rationale: The optimization targets only F64 band GEMM on Apple arm64 SIMD builds. Existing amd64 SIMD and F32-native paths remain untouched.

## ARM64-F64-GEMM-BAND-ATTRIBUTION-001 {applies: go:cpu.gemmF64Full,go:cpu.gemmF64Tile4x8Neon,asm:cpu.gemmF64Tile4x8Neon,go:cpu.gemmF64BandPortable}
WHEN pure-Go register accumulation and the NEON tile are evaluated, the benchmark record SHALL identify 3 exact SHA-1 commits and report the 2 marginal median speedup ratios independently.

Rationale: The task contains two separable mechanisms. Staged binaries prevent a combined win from hiding a neutral or harmful phase.

## ARM64-F64-EXP-SCOPE-001 {applies: go:cpu.vexpF64Fast~2,go:cpu.vlogisticPairsNeonF64,asm:cpu.vlogisticPairsNeonF64}
WHEN the internal two-lane F64 exponential leaf is available, the first landing SHALL keep backend vexpF64Fast false, preserve the existing SiLU route, and defer backend composites, WKV, and SSM to separately gated work.

## AMD64-SIMD-GEMM-BAND-TEST-BUILD-001
WHEN backend/cpu tests compile on amd64 with GOEXPERIMENT=simd, the backend/cpu test adapter SHALL route F32 through gemmF32BandScalarF64 and make TestGemmBandUnrollIsBitExact pass with 0 undefined symbols.

## ARM64-F32-MHA-BAND-TILE-001
WHEN an F32 MHA forward band is scheduled on arm64 under goexperiment.simd, the CPU backend SHALL use a band-row count divisible by 4 so every complete band feeds only whole rows into the four-row NEON GEMM tile.

## ARM64-F32-MHA-BAND-PERF-001
WHEN three paired count-seven M2 campaigns measure causal MHA512, the MHA band selector SHALL retain the selected band only if every median is at least 1.15x faster than control 30.

## ARM64-F32-MHA-BAND-NUMERIC-001
WHEN the selected ARM64 band schedule executes deterministic causal, full, and GQA F32 fixtures, the CPU backend SHALL preserve the exact control output digest and satisfy CPU-002 relative 2e-3 and absolute 1e-4 parity.

## ARM64-F32-MHA-BAND-SCOPE-001
WHEN the build is not arm64 with goexperiment.simd or the MHA route is F64, backward, or query length below 16, the CPU backend SHALL preserve the existing 30-row non-target constant and prior route without selecting the ARM64 band override.

## ARM64-F32-MHA-BAND-PROFILE-001
WHEN a 5 second MHA512 forward CPU profile is captured after promotion, the ARM64 MHA implementation SHALL make gemmF32RowsScalar flat samples no more than 5 percent of gemmF32Tile4x16Neon flat samples while adding zero steady-state allocations.

## ARM64-F32-MHA-BAND-CONTROLS-001
WHEN the paired campaigns measure seq128 and seq512 full and GQA forward controls, the MHA band selector SHALL reject any candidate with a statistically significant control regression at p below 0.05.

## ARM64-EXACT-ABS-PERF-001 {applies: go:cpu.absF32,asm:cpu.absF32BlocksNeon,go:cpu.BenchmarkAbsF32Leaf}
WHEN seven interleaved M2 Pro Go 1.27 campaigns measure preallocated F32 Abs at 2048 and three larger sizes, the ARM64 sign-clear kernel SHALL retain 1.25x median speedup at 2048, at least 0.97x for larger cells, and zero allocations.

Rationale: The small leaf is instruction-bound while larger cells become memory-bound; both the gain and neutral controls must remain explicit.

## ARM64-EXACT-ABS-GO127-001 {applies: go:cpu.absF32,go:cpu.TestAbsF32Arm64ExactAllLengths,go:cpu.TestAbsF32Arm64ExactInPlace}
WHEN F32 Abs compiles on arm64 with Go 1.27 or newer, the CPU backend SHALL select the sign-clear assembly so outputBits equals inputBits AND 0x7fffffff for every input.

Rationale: Go 1.27 preserves signaling-NaN payload bits in the scalar conversion oracle.

## ARM64-EXACT-ABS-GO126-001 {applies: go:cpu.absF32,go:cpu.TestAbsF32Arm64ExactAllLengths,go:cpu.TestAbsF32Arm64ExactInPlace}
WHEN F32 Abs compiles on arm64 with Go 1.26, the CPU backend SHALL select the NaN-quieting assembly so signaling NaNs set bit 22 while all other magnitude bits remain unchanged.

Rationale: Go 1.26 quiets signaling NaNs in the scalar conversion oracle.

## SCALAR-F64-GELU-DIRECT-SEMANTICS-001 {applies: go:cpu.activationBackwardF64,go:cpu.geluBackwardF64KernelCPU,go:cpu.geluGradF64,go:cpu_test.TestActivationBackwardF64CPUMatchesRef}
WHEN scalar F64 GELU backward executes, the CPU backend SHALL preserve finite-result and signed-zero bits, nonfinite classes, validation, reference fallback, and input immutability while retaining the unchanged geluGradF64 expression.

Rationale: R-01M236QP4YEFD and DEVIRTUALIZING-REMOVES-AN-FMA-BARRIER-001 require a one-ulp mutation before specialization; the current ARM64 scalar reference tolerance remains zero and no SIMD capability is enabled.

## SCALAR-F64-GELU-DIRECT-PERF-001 {applies: go:cpu.geluBackwardF64KernelCPU,go:cpu_test.BenchmarkGELUBackwardF64DirectDispatch}
WHEN three alternating count-seven M2 Pro Go1.27.1 campaigns measure 262144-element GELU backward at GOMAXPROCS1, the promotion gate SHALL require at least 1.05x median improvement with p below 0.05 in every campaign.

Rationale: This is an attribution experiment before a SIMD redesign; scalar erf and exp still dominate. PROC-INTERLEAVE-001 requires small effects to exceed within-arm noise. An inconclusive experiment is rejected without a speedup claim, with all raw campaigns retained.

## SCALAR-F64-GELU-DIRECT-CONTROLS-001 {applies: go:cpu.geluBackwardF64KernelCPU,go:cpu_test.BenchmarkGELUBackwardF64DirectDispatch}
WHEN three campaigns measure 2048-element GOMAXPROCS1/12 and 262144-element GOMAXPROCS12 controls, the direct-call GELU promotion gate SHALL reject reproducible time regressions above 3 percent or allocation increases.

Rationale: Retain all raw samples, discarded warmup boundaries, frozen binary hashes and build flags; small effects must satisfy PROC-INTERLEAVE-001. Preserve the AMD64 SIMD route and do not enable the ARM64 GELU SIMD gate.

## ARM64-F64-GELU-NUMERIC-001 {applies: go:cpu.vgeluF64~3,go:cpu.vgeluGradF64~3}
WHEN ARM64 SIMD evaluates eligible finite F64 GELU forward or backward, the dedicated GELU route SHALL match the exact-erf reference within 1e-12 times max(1,abs(reference)) and preserve bit-identical vector and scalar-tail results for eligible spans.

## ARM64-F64-GELU-SCOPE-001 {applies: go:cpu.geluKernelCPU,go:cpu.geluBackwardF64KernelCPU,go:cpu.vexpF64Fast~2}
WHEN F64 GELU selects the experimental ARM64 implementation, the CPU backend SHALL use a dedicated GELU capability, keep global vexpF64Fast false, and preserve default, AMD64, F32, reference, and unrelated operation arithmetic.

## ARM64-F64-GELU-FALLBACK-001 {applies: go:cpu.vgeluF64~3,go:cpu.vgeluGradF64~3}
WHEN an ARM64 GELU wrapper call contains any lane outside the declared eligibility domain, the entire wrapper call SHALL match scalar finite result bits and NaN classes, keep TestGELUBackwardF64DirectSpecialValues active, and modify 0 input elements.

## ARM64-F64-GELU-PERF-001 {applies: go:cpu.geluKernelCPU,go:cpu.geluBackwardF64KernelCPU}
WHEN three paired count-seven M2 Go1.27.1 campaigns measure 262144-element GELU forward and backward, the promotion gate SHALL require 1.25x serial and 1.05x parallel public-operation speedup with p below 0.05 in every campaign.

## ARM64-F64-GELU-EXP-ORDER-001 {applies: go:cpu.vgeluGradF64~3}
WHEN the ARM64 SIMD backward kernel evaluates the erfc and PDF factors, the exponential composition SHALL evaluate exp(-y*y) and exp(-0.5*x*x) separately with y=x*invSqrt2, preserving each rounded argument.

## ARM64-F64-GELU-CONTROLS-001 {applies: go:cpu.geluKernelCPU,go:cpu.geluBackwardF64KernelCPU}
WHEN the GELU candidate is benchmarked at 2048 elements or against non-target controls, the promotion gate SHALL reject reproducible time regressions above 3 percent or allocation increases across 3 paired campaigns.

## ARM64-F64-GELU-DOMAIN-001 {applies: go:cpu.vgeluF64~3,go:cpu.vgeluGradF64~3}
WHEN an ARM64 F64 GELU wrapper selects vector arithmetic, the preflight SHALL require every x to be finite with abs(x)<=32 and every backward g to be zero or finite with 1e-150<=abs(g)<=8.

## ARM64-F64-GELU-UNIFORM-SMALL-001 {applies: go:cpu.erfF64x2GELU}
WHEN ARM64 GELU erf bypasses exp/P/Q, the erfF64x2GELU shortcut SHALL require 2 lanes with abs(y)<1 and return bit-identical erfSmall, preserving the complete path for every other pair.

## CPU-ALLOC-SITE-CAPTURE-001 {applies: go:cpu_test.TestCPUControlAllocationSites}
WHEN TestCPUControlAllocationSites is enabled, the diagnostic SHALL record exactly 1024 Softplus calls between MemStats boundaries using two fixed 65536-record buffers, with 0 runtime kernel changes.

## CPU-ALLOC-SITE-RAW-001 {applies: go:cpu_test.formatAllocationSiteSnapshot,go:cpu_test.TestCPUControlAllocationSites}
WHEN allocation-site evidence is serialized, the diagnostic SHALL preserve every raw MemProfileRecord and ordered CallersFrames entry, write pprof after raw post capture, and keep tail counters separate.

## CPU-ALLOC-SITE-LIFETIME-001 {applies: go:cpu_test.TestCPUControlAllocationSites}
WHEN allocation-site artifacts are serialized, the capture SHALL call runtime.KeepAlive for both raw record buffers after the final tail JSON write and artifact closes.
## ARM64-CAUSAL-BWD-EXACT-001 {applies: go:cpu.mhaBwdGemmBand,go:cpu.mhaBwdGemmF32}
WHEN arm64 SIMD causal backward pruning executes, the CPU implementation SHALL preserve all 3 gradients, input immutability, finite-result bits, signed-zero bits, and nonfinite classes against the frozen full-rectangle algorithm.

Rationale: R-01M26VGN74EMG: masked 0*x is not safely removable for nonfinite operands. Explicit fallback must preserve exceptional semantics. CPU-002 reference tolerance is unchanged; this candidate additionally preserves current finite bits.

## ARM64-CAUSAL-BWD-PERF-001 {applies: go:cpu.mhaBwdGemmF32}
WHEN causal backward pruning is promoted, the gate SHALL require 3 interleaved count-seven campaigns with significant whole-backward gains at seq256/512, 0 reproducible GPT/control regressions above 3 percent, and 0 allocation increases.

Rationale: Target Go1.27.1 M2 Pro CGO0 SIMD GOMAXPROCS12; significant means p<0.05. Warmup retained/excluded; medians and dispersion required; sub10% claims require near5% arm spread. PERF-010 force-off establishes removable whole-operation work. No external leadership claim from internal A/B.

## ARM64-CAUSAL-BWD-SCOPE-001 {applies: go:cpu.mhaBwdGemmBand,go:cpu.mhaBwdGemmF32}
WHEN the call is outside eligible arm64 SIMD causal backward pruning, the CPU backend SHALL preserve prior execution with 0 changes to forward, F64, generic drivers, AMD64, default builds, noncausal calls, or backward band size 128.

Rationale: Pure Go algorithm/layout experiment, not forward-copy or worker-pool tuning. Window!=0 and exceptional inputs may use unchanged fallback.

## AMX-GENERATION-LOAD-WIDTH-001 {applies: go:cpu.amxSupported,go:cpu.gemmF32TileAMX32x32,asm:cpu.gemmF32TileAMX32x32}
WHEN raw AMX dispatch selects a tile, the dispatcher SHALL use pair loads for exact M1 families and quad loads for exact M2/M3 families, retaining portable fallback for unsupported names or sysctl failures.

Rationale: R-01M274Z25WFEK: M1 ignores AMX load descriptor bit 60; the previous M1/M2/M3 predicate incorrectly enabled the M2 quad-load loop on M1. Do not disable supported M1 arithmetic or infer generation capability from AMX presence.

## AMX-GENERATION-NUMERICS-001 {applies: asm:cpu.gemmF32TileAMX32x32,go:cpu.TestGemmAMXMatchesReference}
WHEN a generation-specific AMX tile executes, the tile SHALL accumulate K in ascending FMA order, overwrite the complete 32x32 destination, remain non-calling between AMX_SET and AMX_CLR, and satisfy CPU-002 for tails and repeated calls.

Rationale: The generation repair must fix missing input register loads without changing reduction order, leaving stale destination elements, skipping M1 tests, or widening tolerances. Pair versus quad finite bits are expected identical on hardware supporting both paths.

## AMX-GENERATION-M2-PRESERVATION-001 {applies: go:cpu.gemmF32AMXCompute}
WHEN the generation repair is qualified on M2, the report SHALL compare identical prebuilt harnesses across five shapes and three interleaved count-seven campaigns, blocking reproducible significant regressions above 3 percent or allocation increases without claiming M1 speed.

Rationale: P-01M275KYPYFG0 freezes Go 1.27.1 CGO0 SIMD GOMAXPROCS12, 500 ms per cell, retained excluded warmups, separate reviewed preflight, no concurrent owned work or sample selection, and unchanged packing/pool thresholds. Public Git contains source, small sanitized samples, and authored summaries only.

## AMD64-ROW-PASS-TEST-SEMANTICS-001 {applies: go:cpu.TestSoftmaxRowPassNeonParity,go:cpu.TestRowMaxF32NeonSpecialValues,go:cpu.rowMaxF32,go:cpu.axpbRowF32}
WHEN AMD64 SIMD row-pass tests execute, the tests SHALL check native VMAXPS lane reduction, fused vector affine prefixes, rounded scalar tails, exact scaling, special values, and input preservation while ARM64 retains its separate scalar-bit contract.

Rationale: P-01M276R107ERM repairs test scoping only. Existing AVX MulAdd/Max behavior must not be changed to satisfy ARM64-only tests; preserve the full end-to-end softmax reference gate.

## WKV-DYADIC-GOLDEN-PROVENANCE-001 {applies: go:cpu.TestWKVOpIsBitIdentical,go:cpu.wkvOpDigest}
WHEN WKV replacement goldens are frozen, the exact test SHALL use architecture-identical dyadic inputs, separate native architecture/build-mode output digests, and retain legacy fixture reference parity without widening tolerances or treating diagnostic output as golden acceptance.

Rationale: ADR-01M276PVRWEA0 separates prohibited-fixture migration from implementation-induced bit changes. No valid unchanged-fixture default golden changes. Native AMD64 Ubuntu/Windows values must agree; Rosetta is forbidden for harvesting.

## AMX-GENERATION-NONFINITE-ORACLE-001 {applies: go:cpu.TestGemmAMXMatchesReference,go:cpu.checkTolerance}
WHEN AMX generation parity is checked, the oracle SHALL reject nonfinite results from finite inputs, verify all 1024 tile elements are overwritten, compare nonfinite classes explicitly, and check required zero signs before finite tolerances.

Rationale: A diff > limit comparison alone accepts NaN silently. The generation repair needs a non-vacuous class-aware reference and reached load-width mutation evidence.
