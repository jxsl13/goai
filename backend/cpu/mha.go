package cpu

import (
	"fmt"
	"math"
	"runtime"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

const decodeKeyBlockRows = 256

// Packed blocks contain decodeKeyBlockRows rows in head-major order.
type packDecodeKeys func([]float32, mhaGeo) [][]float32
type decodeAttentionF32 func(q, k, v, out []float32, geo mhaGeo, work appendAttentionWork) bool

type appendAttentionTeam interface {
	RunDecodeRows(n int, wide bool, body func(lo, hi int)) bool
	ParkAppendAttention(in []*tensor.Tensor, attrs backend.Attrs)
}

type appendAttentionWork struct {
	team  appendAttentionTeam
	in    []*tensor.Tensor
	attrs backend.Attrs
}

func (w appendAttentionWork) park() {
	if w.team != nil {
		w.team.ParkAppendAttention(w.in, w.attrs)
	}
}

func mhaKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	out, err := mhaForwardCPU(ctx, in, attrs, nil, nil, nil)
	if err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

// Optimized fused attention (§T599, profile-driven: the GPT cpu training step
// spent 45% of its samples in ref's interface-arithmetic MHA backward and 13%
// in its forward). Same semantics as backend/ref's kernels — GQA/MQA, causal,
// KV-cache offset (forward), ALiBi, sliding window, YaRN-folded scale — on
// contiguous typed slices. Forward parallelizes over (head, query row);
// backward over KV-HEAD GROUPS, whose dQ/dK/dV regions are disjoint (the rep
// query heads of a group share exactly that group's K/V columns), so there is
// no scatter contention and no atomics. All accumulation in f64 (§V10); dK/dV
// accumulate in f64 scratch and store once — more accurate than ref's
// through-the-tensor sums, inside the ulps parity budget (§T596's V9 note).
func mhaForwardCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs, pack packDecodeKeys, decode decodeAttentionF32, out *tensor.Tensor) (*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: mha wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	if q.Ndim() != 2 || k.Ndim() != 2 || v.Ndim() != 2 {
		return nil, fmt.Errorf("cpu: mha needs rank-2 [seq,dmodel]")
	}
	sq, dm := q.Shape()[0], q.Shape()[1]
	sk := k.Shape()[0]
	pa, _ := attrs.(backend.AttnAttrs)
	pa = pa.WithDefaults()
	batch := pa.Batch
	if batch < 1 || sq%batch != 0 || sk%batch != 0 {
		return nil, fmt.Errorf("cpu: mha batch %d must divide Q/K rows %d/%d", batch, sq, sk)
	}
	if batch > 1 {
		out := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
		qRows, kvRows := sq/batch, sk/batch
		one := pa
		one.Batch = 1
		for b := range batch {
			qb, _ := q.Slice(0, b*qRows, (b+1)*qRows)
			kb, _ := k.Slice(0, b*kvRows, (b+1)*kvRows)
			vb, _ := v.Slice(0, b*kvRows, (b+1)*kvRows)
			part, err := mhaKernelCPU(ctx, []*tensor.Tensor{qb, kb, vb}, one)
			if err != nil {
				return nil, err
			}
			n := part[0].Numel()
			switch q.Dtype() {
			case tensor.F32:
				copy(out.Storage().F32()[b*n:(b+1)*n], part[0].Contiguous().Storage().F32()[:n])
			case tensor.F64:
				copy(out.Storage().F64()[b*n:(b+1)*n], part[0].Contiguous().Storage().F64()[:n])
			}
		}
		return out, nil
	}
	heads := pa.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("cpu: mha dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := pa.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("cpu: mha heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	rep := heads / kvHeads
	kvDM := kvHeads * dk
	if k.Shape()[1] != kvDM || !v.Shape().Equal(k.Shape()) {
		return nil, fmt.Errorf("cpu: mha K/V must be [sk,%d] (kv_heads·dk), got %v/%v", kvDM, k.Shape(), v.Shape())
	}
	if sq > sk {
		return nil, fmt.Errorf("cpu: mha query len %d exceeds key len %d", sq, sk)
	}
	causal := pa.Causal
	scale := pa.Scale / math.Sqrt(float64(dk))
	off := sk - sq
	var slopes []float64
	if pa.ALiBi {
		slopes = backend.ALiBiSlopes(heads)
	}
	window := pa.Window

	geo := mhaGeo{sq: sq, sk: sk, dm: dm, dk: dk, kvDM: kvDM, heads: heads, rep: rep,
		off: off, window: window, causal: causal, scale: scale, slopes: slopes}
	if out == nil {
		out = tensor.NewOn(ctx.Device(), q.Dtype(), tensor.Shape{sq, dm})
	}
	qc, kc, vc := q.Contiguous(), k.Contiguous(), v.Contiguous()
	// Concrete typed instantiations (§T602): the previous per-element closure
	// reads were 11% of the training profile; generics devirtualize them.
	switch {
	case q.Dtype() == tensor.F64:
		qf, kf, vf, dst := qc.Storage().F64(), kc.Storage().F64(), vc.Storage().F64(), out.Storage().F64()
		if scope, ok := ctx.Backend.(*gptAttentionF64Backend); ok {
			geo.savedF64 = scope.retain(gptAttentionKey{q, k, v, pa}, geo, qf, kf)
		}
		if (mhaForwardF64AMX == nil || !mhaForwardF64AMX(qf, kf, vf, dst, geo)) &&
			!mhaForwardVector(qf, kf, vf, dst, geo, mhaF64Vector, mhaBoundedF64Inputs, simd.ExpSumF64Exact) {
			mhaFwd(qf, kf, vf, dst, geo)
		}
	//perfscan:ignore PS3070 one-time routing-gate constant reused fwd/bwd; not a loop
	case f32NativeKernels && sq >= mhaGemmMinSeq:
		// Perf builds: route the two per-head matmuls (QKᵀ, A·V) through the
		// f32-native SIMD gemmF32 (ADR-0021/0026 tolerance, not ulps-exact).
		var saved *gptSavedAttention
		if scope, ok := ctx.Backend.(*gptAttentionBackend); ok {
			saved = scope.retain(q, k, v, pa, geo)
		}
		mhaFwdGemmF32Saved(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), out.Storage().F32(), geo, saved)
	default:
		qf, kf, vf, dst := qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), out.Storage().F32()
		if singleKeyDecodeF32(qf, kf, vf, dst, geo) || groupedDecodeF32(qf, kf, vf, dst, geo, pack) {
			break
		}
		if decode != nil {
			team, _ := ctx.Backend.(appendAttentionTeam)
			work := appendAttentionWork{team: team, in: in, attrs: attrs}
			if decode(qf, kf, vf, dst, geo, work) {
				break
			}
			work.park()
		}
		if (sq < mhaAMXF32MinSeq || mhaForwardF32AMX == nil || !mhaForwardF32AMX(qf, kf, vf, dst, geo)) &&
			!mhaForwardF32Native(qf, kf, vf, dst, geo) {
			mhaFwd(qf, kf, vf, dst, geo)
		}
	}
	return out, nil
}

// mhaGemmMinSeq gates the gemm-routed attention path: below this query length
// (decode/GEMV shapes) the Kᵀ/V packing traffic is the same order as the
// matmuls themselves, so the scalar row kernel stays faster.
const mhaGemmMinSeq = 16

// mhaFwdGemmF32 is the gemm-routed f32 attention forward of the perf builds
// (f32NativeKernels). Structure — TWO parallelWork barriers total (the first
// per-head-sequential cut of this path spent >80% of its profile in pool
// wake/park churn across ~50 barriers):
//
//  1. one pass packing every KV head's Kᵀ[dk,sk] and V[sk,dk];
//  2. one pass over the heads·sq query rows, each worker running the WHOLE
//     band-local pipeline on its contiguous row band: pack Q rows → S = Q·Kᵀ
//     (gemmF32Rows, the f32-native SIMD band kernel) → stable softmax
//     (scale/ALiBi/causal/window in f64, masked columns zeroed) → O = P·V
//     (gemmF32Rows) → scatter into out. Rows are independent given the packs,
//     so there is no cross-band dependency.
//
// The full [sq,sk] score rectangle is computed even under causal masking — the
// SIMD gemm is far faster than a scalar triangle, masked entries are ignored
// (scores) or zeroed (weights), and uniform per-row work keeps the static
// chunking balanced.
func mhaFwdGemmF32(q, k, v, out []float32, g mhaGeo) {
	mhaFwdGemmF32Saved(q, k, v, out, g, nil)
}

func mhaFwdGemmF32Saved(q, k, v, out []float32, g mhaGeo, saved *gptSavedAttention) {
	sq, sk, dk, kvDM := g.sq, g.sk, g.dk, g.kvDM
	kvHeads := g.heads / g.rep
	ktP, vhP := getF32Raw(kvHeads*dk*sk), getF32Raw(kvHeads*sk*dk) // fully overwritten
	defer putF32(ktP)
	defer putF32(vhP)
	kt, vh := *ktP, *vhP
	span := dk * sk
	mhaPackHeadMatrices(sk, dk, kvDM, kvHeads,
		mhaHeadPack{src: k, dst: kt, headStride: span, transpose: true},
		mhaHeadPack{src: v, dst: vh, headStride: span},
	)
	// Dynamic band scheduling (the NEON gemm entry's scheme): static equal
	// chunks leave the wall clock to the slowest worker — the causal work
	// (score-gemm columns and softmax exps) grows with the row index, and the
	// M-series E-cores lag the P-cores. Each worker pulls (head, row-band)
	// tasks off an atomic counter in DESCENDING-cost order (high row bands
	// first), so the cheap bands fill the tail instead of straggling it.
	rowWork := dk*sk + 4*sk + sk*dk
	bands := (sq + mhaFwdBandRows - 1) / mhaFwdBandRows
	nTasks := g.heads * bands
	workers := max(runtime.GOMAXPROCS(0), 1)
	var next atomic.Int64
	parallelWork(workers, (g.heads*sq*rowWork+workers-1)/workers, func(_, _ int) {
		for {
			t := int(next.Add(1)) - 1
			if t >= nTasks {
				return
			}
			h, b := t%g.heads, bands-1-t/g.heads
			i0 := b * mhaFwdBandRows
			iN := min(mhaFwdBandRows, sq-i0)
			mhaFwdGemmBand(q, kt, vh, out, g, h, i0, iN, saved)
		}
	})
}

// mhaFwdGemmBand runs the forward pipeline for rows [i0,i0+iN) of head h.
func mhaFwdGemmBand(q, kt, vh, out []float32, g mhaGeo, h, i0, iN int, saved *gptSavedAttention) {
	sk, dk, dm := g.sk, g.dk, g.dm
	accelerated := mhaAcceleratedBand(g) && iN%16 == 0
	kv := h / g.rep
	kth := kt[kv*dk*sk : (kv+1)*dk*sk]
	vhh := vh[kv*sk*dk : (kv+1)*sk*dk]
	qOff := h * dk
	// Causal: no row of this band attends beyond key g.off+i0+iN-1, so the
	// score gemm skips the fully-masked column span (rounded up to whole
	// 16-wide tiles). The skipped columns hold stale scratch — the softmax
	// pass never reads past each row's jmax and zeroes them for the P·V gemm.
	jHi := sk
	if g.causal {
		jHi = min((g.off+i0+iN+15)&^15, sk)
	}
	slot, width := saved.rows(h, i0, iN)
	if slot != nil {
		if saved.releaseMapping != nil &&
			mhaFwdGemmBandView(q[i0*dm+qOff:], kth, vhh, out[i0*dm+qOff:], slot, g, h, i0, iN, jHi, width) {
			return
		}
	} else if accelerated && g.off == 0 && sk >= 4096 && mhaBandAccelerateView != nil &&
		mhaFwdGemmBandCompact(q[i0*dm+qOff:], kth, vhh, out[i0*dm+qOff:], g, h, i0, iN, jHi) {
		return
	}
	qbP, sbP, obP := getF32Raw(iN*dk), getF32Raw(iN*sk), getF32Raw(iN*dk)
	defer putF32(qbP)
	defer putF32(sbP)
	defer putF32(obP)
	qb, sb, ob := *qbP, *sbP, *obP
	for r := range iN {
		copy(qb[r*dk:(r+1)*dk], q[(i0+r)*dm+qOff:(i0+r)*dm+qOff+dk])
	}
	if slot != nil {
		packed := g
		packed.dm = dk
		if mhaFwdGemmBandView(qb, kth, vhh, ob, slot, packed, h, i0, iN, jHi, width) {
			for r := range iN {
				copy(out[(i0+r)*dm+qOff:][:dk], ob[r*dk:][:dk])
			}
			return
		}
	}
	mhaBandProduct(accelerated, qb, kth, sb, iN, dk, sk, jHi)
	mhaSoftmaxBandF32(sb, g, h, i0, iN)
	if slot != nil {
		for r := range iN {
			copy(slot[r*width:][:width], sb[r*sk:][:width])
		}
	}
	// P·V. The score gemm above is column-bounded to jHi but the P·V contraction was
	// not — it multiplied the full sk columns even though the softmax zeroed every
	// weight in [jHi, sk) (every band row's jmax ≤ jHi). P·V is the larger of the two
	// band gemms, so for causal shapes ~1/3 of all forward gemm flops were spent on
	// provably-zero weights. Bound the contraction to jHi: compact each row's live
	// [0,jHi) weights to stride jHi (in place — jHi ≤ sk so the forward row copy never
	// clobbers an unread row) and read only the first jHi rows of V. The dropped
	// columns held exactly 0.0, so 0·v=0 adds nothing — the retained terms keep their
	// order, so the result matches the full-width gemm within the f32 MHA parity budget.
	if jHi < sk {
		for r := 1; r < iN; r++ {
			copy(sb[r*jHi:r*jHi+jHi], sb[r*sk:r*sk+jHi])
		}
		mhaBandProduct(accelerated, sb, vhh, ob, iN, jHi, dk, dk)
	} else {
		mhaBandProduct(accelerated, sb, vhh, ob, iN, sk, dk, dk)
	}
	for r := range iN {
		copy(out[(i0+r)*dm+qOff:(i0+r)*dm+qOff+dk], ob[r*dk:(r+1)*dk])
	}
}

// mhaFwdGemmBandCompact writes scores into the causal prefix directly and
// consumes them in place. The caller replays the packed band if Accelerate
// encounters an exceptional value in either product.
func mhaFwdGemmBandCompact(q, kt, v, out []float32, g mhaGeo, h, i0, iN, columns int) bool {
	probabilities := getF32Raw(iN * columns)
	defer putF32(probabilities)
	return mhaFwdGemmBandView(q, kt, v, out, *probabilities, g, h, i0, iN, columns, columns)
}

func mhaFwdGemmBandView(q, kt, v, out, probabilities []float32, g mhaGeo, h, i0, iN, columns, stride int) bool {
	if !mhaScoreProbabilities(q, kt, probabilities, g, h, i0, iN, columns, stride) {
		return false
	}
	return mhaBandAccelerateView(probabilities, v, out, iN, columns, g.dk, stride, g.dk, g.dm, false)
}

var mhaBandScore func(q, kt, out []float32, rows, inner, columns, lda, ldb, ldc, firstLive int) ([mhaBwdBandRows]float32, bool)
var mhaScaledExp func([]float32, float32, float32) float32

func mhaScoreProbabilities(q, kt, out []float32, g mhaGeo, h, i0, iN, columns, stride int) bool {
	scale := float32(g.scale)
	if mhaBandScore != nil && mhaScaledExp != nil && g.causal && g.off == 0 && g.window == 0 &&
		g.slopes == nil && iN <= mhaBwdBandRows && columns >= 256 && i0+iN <= columns && scale > 0 && scale <= 1 {
		maxes, ok := mhaBandScore(q, kt, out, iN, g.dk, columns, g.dm, g.sk, stride, i0+1)
		if !ok {
			return false
		}
		mhaNormalizeScoredRows(out, maxes[:iN], stride, i0+1, scale)
		return true
	}
	if !mhaBandAccelerateView(q, kt, out, iN, g.dk, columns, g.dm, g.sk, stride, false) {
		return false
	}
	g.sk = stride
	mhaSoftmaxBandF32(out, g, h, i0, iN)
	return true
}

func mhaNormalizeScoredRows(scores, maxes []float32, stride, firstLive int, scale float32) {
	for r, rawMax := range maxes {
		row := scores[r*stride:][:stride]
		live := row[:firstLive+r]
		// Multiplication by a positive scale preserves the maximum. Recompute
		// after scaling if underflow creates signed-zero ties.
		m := rawMax * scale
		var sum float32
		if m == 0 {
			scaleRowF32(live, scale)
			sum = vexpRowF32(live, rowMaxF32(live))
		} else {
			sum = mhaScaledExp(live, m, scale)
		}
		scaleRowF32(live, 1/sum)
		clear(row[len(live):])
	}
}

// mhaSoftmaxBandF32 turns rows [i0,i0+iN) of head h's raw QKᵀ products (sb,
// band-local [iN,sk]) into softmax weights in place: scale (+ALiBi) and the
// stable max-shift exp/sum run in f64, the normalized weight is narrowed to
// f32 once, and every masked column is zeroed so a following full-rectangle
// P·V gemm adds exactly 0 for it.
func mhaSoftmaxBandF32(sb []float32, g mhaGeo, h, i0, iN int) {
	if vexpF32Fast {
		// SIMD perf build: f32-native band softmax with a vectorized exp — 4-wide
		// NEON on arm64, 8-wide AVX2 on amd64 (vexp.go / vexp_amd64.go). After the
		// T657 gemm routing, scalar math.Exp was ~35% of the forward. Compile-time
		// const: the plain (no-simd) build keeps this scalar body bit-for-bit.
		mhaSoftmaxBandVexpF32(sb, g, h, i0, iN)
		return
	}
	sk := g.sk
	rowP := getF64(sk)
	defer putF64(rowP)
	row := *rowP
	for r := range iN {
		i := i0 + r
		jmin, jmax := g.bounds(i)
		sr := sb[r*sk : (r+1)*sk : (r+1)*sk]
		m := math.Inf(-1)
		for j := jmin; j < jmax; j++ {
			x := float64(sr[j]) * g.scale
			if g.slopes != nil {
				x += g.slopes[h] * float64(j-(g.off+i))
			}
			row[j] = x
			if x > m {
				m = x
			}
		}
		var sum float64
		for j := jmin; j < jmax; j++ {
			e := math.Exp(row[j] - m)
			row[j] = e
			sum += e
		}
		inv := 1 / sum
		clear(sr[:jmin])
		for j := jmin; j < jmax; j++ {
			sr[j] = float32(row[j] * inv)
		}
		clear(sr[jmax:])
	}
}

// mhaGeo bundles the attention geometry and attributes shared by the typed cores.
type mhaGeo struct {
	sq, sk, dm, dk, kvDM, heads, rep, off, window int
	causal                                        bool
	scale                                         float64
	slopes                                        []float64
	savedF64                                      *gptSavedF64Attention
}

// dot4 is Σ a[d]·b[d] in f64 with FOUR independent accumulators — the
// single-accumulator form serializes on the FP-add latency (one madd per
// ~4 cycles); four chains keep the FPU pipeline full. Reassociating the dot
// perturbs the pre-softmax score by a few ulps: well inside the f32 parity
// budget (5e-5), but MEASURED to breach the f64 one (~4 ulps) through the
// backward's dS=a·(dA−dot) cancellation — mha-bwd/parallel/f64/dQ differed by
// 1.2e-15 relative. So only the f32 instantiations call this; f64 keeps ref's
// sequential dot.
func dot4[T float32 | float64](a []float64, b []T) float64 {
	var s0, s1, s2, s3 float64
	d := 0
	for ; d+3 < len(a) && d+3 < len(b); d += 4 {
		s0 += a[d] * float64(b[d])
		s1 += a[d+1] * float64(b[d+1])
		s2 += a[d+2] * float64(b[d+2])
		s3 += a[d+3] * float64(b[d+3])
	}
	//perfscan:ignore PS3010 <4-element remainder tail of dot4
	for ; d < len(a) && d < len(b); d++ {
		s0 += a[d] * float64(b[d])
	}
	return (s0 + s1) + (s2 + s3)
}

// dot4x4 returns the four dots of a against b0..b3 over ONE pass of a. Each is computed exactly
// as dot4 computes it — four accumulators over the same ascending d, combined as (s0+s1)+(s2+s3),
// with the <4 remainder folded into the first — so four jammed keys score bit-identically to four
// dot4 calls. What it buys is the query row: read once for four keys instead of four times, with
// sixteen independent chains in flight. The F64 score arm has jammed its keys since T9xx; this is
// the same jam for the arm that pre-widens the query, which could not use it because its
// reduction sits behind dot4.
func dot4x4[T float32 | float64](a []float64, b0, b1, b2, b3 []T) (float64, float64, float64, float64) {
	var p0, p1, p2, p3 float64
	var q0, q1, q2, q3 float64
	var r0, r1, r2, r3 float64
	var t0, t1, t2, t3 float64
	n := len(a)
	n = min(n, len(b0), len(b1), min(len(b2), len(b3)))
	d := 0
	//perfscan:ignore PS3066 already register-jammed dot4x4 fastpath plus remainder
	for ; d+3 < n; d += 4 {
		a0, a1, a2, a3 := a[d], a[d+1], a[d+2], a[d+3]
		p0 += a0 * float64(b0[d])
		p1 += a1 * float64(b0[d+1])
		p2 += a2 * float64(b0[d+2])
		p3 += a3 * float64(b0[d+3])
		q0 += a0 * float64(b1[d])
		q1 += a1 * float64(b1[d+1])
		q2 += a2 * float64(b1[d+2])
		q3 += a3 * float64(b1[d+3])
		r0 += a0 * float64(b2[d])
		r1 += a1 * float64(b2[d+1])
		r2 += a2 * float64(b2[d+2])
		r3 += a3 * float64(b2[d+3])
		t0 += a0 * float64(b3[d])
		t1 += a1 * float64(b3[d+1])
		t2 += a2 * float64(b3[d+2])
		t3 += a3 * float64(b3[d+3])
	}
	//perfscan:ignore PS3010 <4 remainder tail of dot4x4
	for ; d < n; d++ {
		av := a[d]
		p0 += av * float64(b0[d])
		q0 += av * float64(b1[d])
		r0 += av * float64(b2[d])
		t0 += av * float64(b3[d])
	}
	return (p0 + p1) + (p2 + p3), (q0 + q1) + (q2 + q3),
		(r0 + r1) + (r2 + r3), (t0 + t1) + (t2 + t3)
}

// scoreRowF32 fills row[jmin:jmax) with the scaled (and optionally ALiBi-biased) scores of one
// query row against the keys, four keys per pass over the query, and returns the running maximum.
// It is a SEPARATE FUNCTION rather than a branch inside mhaFwd on purpose: written inline, the
// extra body changed the code the compiler generated for the F64 arm beside it, and one ALiBi
// element of the F64 parity test moved by a single ULP with no arithmetic of that arm touched.
// Keeping the jam behind its own call restores that arm to its previous code exactly.
func scoreRowF32[T float32 | float64](row, qw []float64, k []T, g mhaGeo, h, i, jmin, jmax, kvOff, dk int) float64 {
	if keys, ok := any(k).([]float32); ok {
		if peak, used := scoreShortMHA(row, qw, keys, g, h, i, jmin, jmax, kvOff, dk); used {
			return peak
		}
	}
	m := math.Inf(-1)
	j := jmin
	//perfscan:ignore PS3066 already 4-key-jammed scoreRowF32 fastpath plus remainder
	for ; j+3 < jmax; j += 4 {
		b0 := j*g.kvDM + kvOff
		b1, b2, b3 := b0+g.kvDM, b0+2*g.kvDM, b0+3*g.kvDM
		s0, s1, s2, s3 := dot4x4(qw,
			k[b0:b0+dk:b0+dk], k[b1:b1+dk:b1+dk],
			k[b2:b2+dk:b2+dk], k[b3:b3+dk:b3+dk])
		for o, sv := range [4]float64{s0, s1, s2, s3} {
			sv *= g.scale
			if g.slopes != nil {
				sv += g.slopes[h] * float64(j+o-(g.off+i))
			}
			row[j+o] = sv
			if sv > m {
				m = sv
			}
		}
	}
	for ; j < jmax; j++ {
		kBase := j*g.kvDM + kvOff
		s := dot4(qw, k[kBase:kBase+dk:kBase+dk]) * g.scale
		if g.slopes != nil {
			s += g.slopes[h] * float64(j-(g.off+i))
		}
		row[j] = s
		if s > m {
			m = s
		}
	}
	return m
}

// dot4T is dot4 with both operands in their storage type. The pre-widened
// form (dot4 + widen) was A/B-tested in all three attention kernels: it won
// ~28% in the forward (whose k-loop is load-bound on the score pass) but
// consistently REGRESSED ~5-6% in the backward and FlashAttn (p≤0.017, 7
// interleaved rounds), so those keep the two-convert form.
func dot4T[T ~float32 | ~float64](a, b []T) float64 {
	var s0, s1, s2, s3 float64
	d := 0
	for ; d+3 < len(a) && d+3 < len(b); d += 4 {
		s0 += float64(a[d]) * float64(b[d])
		s1 += float64(a[d+1]) * float64(b[d+1])
		s2 += float64(a[d+2]) * float64(b[d+2])
		s3 += float64(a[d+3]) * float64(b[d+3])
	}
	//perfscan:ignore PS3010 <4 remainder tail of dot4T
	for ; d < len(a) && d < len(b); d++ {
		s0 += float64(a[d]) * float64(b[d])
	}
	return (s0 + s1) + (s2 + s3)
}

// widen copies float64(src[d]) into dst — the query row of the current
// (head, i) is reused across every key j, so its f32→f64 conversions are
// hoisted out of the key loop (exact: conversion is value-preserving, so
// results are bit-identical; only worth it for f32 inputs).
func widen[T float32 | float64](dst []float64, src []T) []float64 {
	dst = dst[:len(src)]
	for d, v := range src {
		dst[d] = float64(v)
	}
	return dst
}

// bounds returns the [jmin, jmax) key range for query row i.
func (g mhaGeo) bounds(i int) (int, int) {
	jmax := g.sk
	if g.causal {
		jmax = g.off + i + 1
	}
	jmin := 0
	if g.window > 0 {
		if lo := g.off + i - g.window + 1; lo > 0 {
			jmin = lo
		}
	}
	return jmin, jmax
}

// mhaFwd is the typed attention forward over raw slices (f64 accumulation, §V10).
//
// Two structural changes vs the straight ref transcription, both value-preserving:
//   - the softmax weight row[j]/sum is computed ONCE per key (ref divides inside
//     the d-loop — dk redundant divisions per key, and FP divide doesn't pipeline);
//   - the output accumulation is interchanged to key-outer/d-inner over acc[dk],
//     so V is read along its contiguous rows instead of at stride kvDM. For every
//     output element the per-key contributions still add in ascending-j order with
//     identical operands, so the result is unchanged (§V9 parity intact).
func mhaFwd[T float32 | float64](q, k, v, out []T, g mhaGeo) {
	_, isF32 := any(q).([]float32) // dot4 reassociation fits the f32 budget only
	rows := func(lo, hi int) {
		//perfscan:ignore PS6008 per-worker scratch once per chunk; negligible vs compute
		scratch := make([]float64, g.sk)
		//perfscan:ignore PS6008 per-worker scratch once per chunk; negligible vs compute
		acc := make([]float64, g.dk)
		//perfscan:ignore PS6008 per-worker scratch once per chunk; negligible vs compute
		qf := make([]float64, g.dk)
		dk := g.dk
		for t := lo; t < hi; t++ {
			h, i := t/g.sq, t%g.sq
			qOff := h * dk
			kvOff := (h / g.rep) * dk
			jmin, jmax := g.bounds(i)
			row := scratch
			saved := g.savedF64.row(h, i)
			if saved != nil {
				row = saved
			}
			qBase := i*g.dm + qOff
			qr := q[qBase : qBase+dk : qBase+dk]
			m := math.Inf(-1)
			//perfscan:ignore PS3054 deliberate f32/f64 parity-budget split; arms must differ
			if isF32 {
				// FOUR KEYS PER PASS OVER THE QUERY ROW, as the F64 arm below has always done.
				// This arm could not: its reduction sits behind dot4, so the query row was
				// re-streamed once per key. Bit-identical — every score keeps dot4's own four
				// accumulators over the same ascending d and the same combination, and the
				// scale, the slope and the maximum are still applied in ascending j.
				m = scoreRowF32(row, widen(qf, qr), k, g, h, i, jmin, jmax, kvOff, dk)
			} else {
				// EIGHT KEYS PER PASS OVER THE QUERY ROW — swept, not argued: at 4, 6 and 8 this
				// arm gave BenchmarkTPAForward_1024 45.22, 43.56 and 42.70 ms and
				// BenchmarkMHA512/fwd/cpu 6.74, 6.79 and 6.47, with eight ahead of four in all
				// six paired rounds of the forward cell (PERF-UNROLL-SWEEP-002).
				//
				// Each score is a dk-term reduction into one
				// accumulator, so this loop is bound by the latency of a dependent add chain rather
				// than by throughput; eight keys give eight independent chains that interleave,
				// and each query element is loaded once for all eight.
				//
				// Bit-identical: every score still sums its own terms in ascending d into its own
				// accumulator, and the scale, the slope and the running maximum are applied to the
				// keys in ascending j exactly as before.
				j := jmin
				for ; j+7 < jmax; j += 8 {
					b0 := j * g.kvDM
					k0 := k[b0+kvOff : b0+kvOff+dk : b0+kvOff+dk]
					b1 := b0 + g.kvDM
					k1 := k[b1+kvOff : b1+kvOff+dk : b1+kvOff+dk]
					b2 := b1 + g.kvDM
					k2 := k[b2+kvOff : b2+kvOff+dk : b2+kvOff+dk]
					b3 := b2 + g.kvDM
					k3 := k[b3+kvOff : b3+kvOff+dk : b3+kvOff+dk]
					b4 := b3 + g.kvDM
					k4 := k[b4+kvOff : b4+kvOff+dk : b4+kvOff+dk]
					b5 := b4 + g.kvDM
					k5 := k[b5+kvOff : b5+kvOff+dk : b5+kvOff+dk]
					b6 := b5 + g.kvDM
					k6 := k[b6+kvOff : b6+kvOff+dk : b6+kvOff+dk]
					b7 := b6 + g.kvDM
					k7 := k[b7+kvOff : b7+kvOff+dk : b7+kvOff+dk]
					var s0, s1, s2, s3, s4, s5, s6, s7 float64
					for d, qv := range qr {
						q := float64(qv)
						s0 += q * float64(k0[d])
						s1 += q * float64(k1[d])
						s2 += q * float64(k2[d])
						s3 += q * float64(k3[d])
						s4 += q * float64(k4[d])
						s5 += q * float64(k5[d])
						s6 += q * float64(k6[d])
						s7 += q * float64(k7[d])
					}
					for o, sv := range [8]float64{s0, s1, s2, s3, s4, s5, s6, s7} {
						sv *= g.scale
						if g.slopes != nil {
							sv += g.slopes[h] * float64(j+o-(g.off+i))
						}
						row[j+o] = sv
						if sv > m {
							m = sv
						}
					}
				}
				for ; j < jmax; j++ {
					kBase := j*g.kvDM + kvOff
					kr := k[kBase : kBase+dk : kBase+dk]
					var s float64
					//perfscan:ignore PS3010 <8 remainder of 8-key-jammed f64 score loop
					for d, qv := range qr {
						s += float64(qv) * float64(kr[d])
					}
					s *= g.scale
					if g.slopes != nil {
						s += g.slopes[h] * float64(j-(g.off+i))
					}
					row[j] = s
					if s > m {
						m = s
					}
				}
			}
			scores := row[jmin:jmax]
			var sum float64
			if isF32 {
				sum = simd.ExpSumF64(scores, scores, m)
			} else {
				sum = simd.ExpSumF64Exact(scores, scores, m)
			}
			ac := acc[:dk]
			for d := range ac {
				ac[d] = 0
			}
			// 2-way unrolled key loop: each ac[d] still adds its j then j+1
			// contribution as two separate roundings in ascending-j order —
			// identical values, half the trips over ac.
			j := jmin
			//perfscan:ignore PS3066 already 2-way-unrolled PV fastpath plus remainder
			for ; j+1 < jmax; j += 2 {
				p0 := row[j] / sum
				p1 := row[j+1] / sum
				if saved != nil {
					saved[j], saved[j+1] = p0, p1
				}
				v0Base := j*g.kvDM + kvOff
				v1Base := (j+1)*g.kvDM + kvOff
				v0 := v[v0Base : v0Base+dk : v0Base+dk]
				v1 := v[v1Base : v1Base+dk : v1Base+dk]
				for d, vv := range v0 {
					s := ac[d] + p0*float64(vv)
					ac[d] = s + p1*float64(v1[d])
				}
			}
			for ; j < jmax; j++ {
				p := row[j] / sum
				if saved != nil {
					saved[j] = p
				}
				vBase := j*g.kvDM + kvOff
				vr := v[vBase : vBase+dk : vBase+dk]
				for d, vv := range vr {
					ac[d] += p * float64(vv)
				}
			}
			or := out[qBase : qBase+dk : qBase+dk]
			for d := range or {
				or[d] = T(ac[d])
			}
		}
	}
	// On Apple Silicon, worker wakeups dominate small causal prefill calls
	// below the GEMM crossover. Run the same row kernel inline there.
	const serialWork = 1 << 18
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" && f32NativeKernels && isF32 &&
		g.causal && g.sq >= 8 && g.sq < mhaGemmMinSeq && g.sk == g.sq &&
		g.dm <= (serialWork-1)/(g.sq*g.sq) && runtime.GOMAXPROCS(0) >= 8 {
		rows(0, g.heads*g.sq)
		return
	}
	parallelWork(g.heads*g.sq, g.sk*g.dk, rows)
}

// mhaBackwardKernelCPU: see the package comment above. Training has sq==sk.
func mhaBackwardKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 4 {
		return nil, fmt.Errorf("cpu: mha-backward wants (Q,K,V,dO), got %d inputs", len(in))
	}
	q, k, v, g := in[0], in[1], in[2], in[3]
	seq, dm := q.Shape()[0], q.Shape()[1]
	if k.Shape()[0] != seq {
		return nil, fmt.Errorf("cpu: mha-backward needs equal Q/K length (got %d/%d); KV-cache is inference-only", seq, k.Shape()[0])
	}
	pa, _ := attrs.(backend.AttnAttrs)
	pa = pa.WithDefaults()
	batch := pa.Batch
	if batch < 1 || seq%batch != 0 || k.Shape()[0]%batch != 0 {
		return nil, fmt.Errorf("cpu: mha-backward batch %d must divide Q/K rows %d/%d", batch, seq, k.Shape()[0])
	}
	if batch > 1 {
		dQ := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
		dK := tensor.NewOn(ctx.Device(), k.Dtype(), k.Shape())
		dV := tensor.NewOn(ctx.Device(), v.Dtype(), v.Shape())
		qRows, kvRows := seq/batch, k.Shape()[0]/batch
		one := pa
		one.Batch = 1
		for b := range batch {
			qb, _ := q.Slice(0, b*qRows, (b+1)*qRows)
			kb, _ := k.Slice(0, b*kvRows, (b+1)*kvRows)
			vb, _ := v.Slice(0, b*kvRows, (b+1)*kvRows)
			gb, _ := g.Slice(0, b*qRows, (b+1)*qRows)
			part, err := mhaBackwardKernelCPU(ctx, []*tensor.Tensor{qb, kb, vb, gb}, one)
			if err != nil {
				return nil, err
			}
			for i, dst := range []*tensor.Tensor{dQ, dK, dV} {
				n := part[i].Numel()
				switch q.Dtype() {
				case tensor.F32:
					copy(dst.Storage().F32()[b*n:(b+1)*n], part[i].Contiguous().Storage().F32()[:n])
				case tensor.F64:
					copy(dst.Storage().F64()[b*n:(b+1)*n], part[i].Contiguous().Storage().F64()[:n])
				}
			}
		}
		return []*tensor.Tensor{dQ, dK, dV}, nil
	}
	heads := pa.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("cpu: mha-backward dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := pa.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("cpu: mha-backward heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	rep := heads / kvHeads
	kvDM := kvHeads * dk
	causal := pa.Causal
	scale := pa.Scale / math.Sqrt(float64(dk))
	var slopes []float64
	if pa.ALiBi {
		slopes = backend.ALiBiSlopes(heads)
	}
	window := pa.Window

	dQ := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
	dK := tensor.NewOn(ctx.Device(), k.Dtype(), k.Shape())
	dV := tensor.NewOn(ctx.Device(), v.Dtype(), v.Shape())
	geo := mhaGeo{sq: seq, sk: seq, dm: dm, dk: dk, kvDM: kvDM, heads: heads, rep: rep,
		off: 0, window: window, causal: causal, scale: scale, slopes: slopes}
	qc, kc, vc, gc := q.Contiguous(), k.Contiguous(), v.Contiguous(), g.Contiguous()
	switch {
	case q.Dtype() == tensor.F64:
		if scope, ok := ctx.Backend.(*gptAttentionF64Backend); ok {
			geo.savedF64 = scope.take(gptAttentionKey{q, k, v, pa})
		}
		qf, kf, vf, gf := qc.Storage().F64(), kc.Storage().F64(), vc.Storage().F64(), gc.Storage().F64()
		dq, dk, dv := dQ.Storage().F64(), dK.Storage().F64(), dV.Storage().F64()
		if mhaBackwardF64AMX == nil || !mhaBackwardF64AMX(qf, kf, vf, gf, dq, dk, dv, geo) {
			mhaBwd(qf, kf, vf, gf, dq, dk, dv, geo)
		}
	//perfscan:ignore PS3070 one-time routing-gate constant; not a loop
	case f32NativeKernels && seq >= mhaGemmMinSeq:
		// Perf builds: route the five per-head matmuls (S, dA, dQ, dV, dK)
		// through the f32-native SIMD band kernel (ADR-0021/0026 tolerance).
		var saved *gptSavedAttention
		if scope, ok := ctx.Backend.(*gptAttentionBackend); ok {
			saved = scope.take(gptAttentionKey{q, k, v, pa})
			if saved != nil {
				defer scope.release(saved)
			}
		}
		mhaBwdGemmF32Saved(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), gc.Storage().F32(),
			dQ.Storage().F32(), dK.Storage().F32(), dV.Storage().F32(), geo, saved)
	default:
		qf, kf, vf, gf := qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), gc.Storage().F32()
		dq, dk, dv := dQ.Storage().F32(), dK.Storage().F32(), dV.Storage().F32()
		if mhaBackwardF32AMX == nil || !mhaBackwardF32AMX(qf, kf, vf, gf, dq, dk, dv, geo) {
			mhaBwd(qf, kf, vf, gf, dq, dk, dv, geo)
		}
	}
	return []*tensor.Tensor{dQ, dK, dV}, nil
}

// mhaBwdBandRows is the query-row band size of the gemm-routed backward: big
// enough that the five band gemms amortize their transposes and packs, small
// enough that heads·(seq/band) tasks fill every core at the training shapes.
const mhaBwdBandRows = 128

// mhaBwdGemmF32 is the gemm-routed f32 attention backward of the perf builds
// (f32NativeKernels) — the same math as mhaBwdHead but with every matmul on
// the f32-native SIMD band kernel, in THREE parallelWork barriers:
//
//  1. pack each KV head's Kᵀ[dk,sk], Vᵀ[dk,sk] and K[sk,dk];
//  2. one pass over (head, query-row band) tasks. Per band: S = Q·Kᵀ →
//     softmax → P; dA = dO·Vᵀ; dS = scale·P∘(dA − rowdot) (rowdot in f64);
//     dQ_band = dS·K (disjoint dQ rows — written directly); and the band's
//     dK/dV PARTIALS dSᵀ·Q_band / Pᵀ·dO_band into its own [sk,dk] slots
//     (full rectangles; masked columns have P = dS = 0 so they add nothing);
//  3. reduce each KV group's rep·bands partials (ascending head-band order)
//     into dK/dV.
//
// The per-band f32 partials regroup the fold vs ref's ascending-i per-group
// accumulation — inside the f32 tolerance this path is gated to (the f64
// backward keeps the exact-order kernels above).
func mhaBwdGemmF32(q, k, v, g, dQ, dK, dV []float32, geo mhaGeo) {
	mhaBwdGemmF32Saved(q, k, v, g, dQ, dK, dV, geo, nil)
}

func mhaBwdGemmF32Saved(q, k, v, g, dQ, dK, dV []float32, geo mhaGeo, saved *gptSavedAttention) {
	seq, dk, kvDM := geo.sq, geo.dk, geo.kvDM
	rep, heads := geo.rep, geo.heads
	kvHeads := heads / rep
	// A fully retained layer can omit Kᵀ because backward already has
	// every Q·Kᵀ result. Partial caches still recompute the early bands.
	kSections := 3
	if saved.complete() {
		kSections = 2
	}
	packP := getF32Raw(kvHeads * kSections * dk * seq)
	defer putF32(packP)
	pack := *packP
	span := dk * seq
	headStride := kSections * span
	valueT := mhaHeadPack{src: v, dst: pack[(kSections-2)*span:], headStride: headStride, transpose: true}
	keyRows := mhaHeadPack{src: k, dst: pack[(kSections-1)*span:], headStride: headStride}
	if !saved.complete() {
		keyT := mhaHeadPack{src: k, dst: pack, headStride: headStride, transpose: true}
		mhaPackHeadMatrices(seq, dk, kvDM, kvHeads, keyT, valueT, keyRows)
	} else {
		mhaPackHeadMatrices(seq, dk, kvDM, kvHeads, valueT, keyRows)
	}

	bands := (seq + mhaBwdBandRows - 1) / mhaBwdBandRows
	// Bands preceding a key's first visible query contribute only
	// positive zero to its partial gradients when Q and dO are finite.
	compact := mhaTrimCausalBackward && geo.causal && seq >= 512 &&
		!mhaExceptionalF32(q, false) && !mhaExceptionalF32(g, false)
	if compact && mhaBwdLongHeads(q, g, dQ, dK, dV, pack, geo, bands, saved) {
		return
	}
	headRows := bands * seq
	if compact {
		headRows = mhaCausalBandRowOffset(bands-1) + seq
	}
	part := heads * headRows * dk
	partP := getF32Raw(2 * part) // store-semantics gemm outputs: fully written
	defer putF32(partP)
	pk, pv := (*partP)[:part], (*partP)[part:]

	// Dynamic (head, band) scheduling in descending-cost order — same
	// rationale as the forward's.
	nTasks := heads * bands
	workers := max(runtime.GOMAXPROCS(0), 1)
	var nextT atomic.Int64
	parallelWork(workers, (nTasks*mhaBwdBandRows*seq*(5*dk+4)/2+workers-1)/workers, func(_, _ int) {
		for {
			t := int(nextT.Add(1)) - 1
			if t >= nTasks {
				return
			}
			h, b := t%heads, bands-1-t/heads
			i0 := b * mhaBwdBandRows
			iN := min(mhaBwdBandRows, seq-i0)
			row, keys := h*headRows+b*seq, seq
			if compact {
				row = h*headRows + mhaCausalBandRowOffset(b)
				keys = i0 + iN
			}
			start, end := row*dk, (row+keys)*dk
			mhaBwdGemmBand(q, g, dQ, pack, pk[start:end], pv[start:end], geo, h, i0, iN, saved)
		}
	})

	if compact {
		mhaReduceCompactPartials(dK, dV, pk, pv, geo, bands, headRows)
		return
	}

	// Reduce each KV group's rep·bands partials (ascending head, then band —
	// a fixed fold order) into dK/dV. Row-parallel; disjoint outputs.
	parallelWork(kvHeads*seq, rep*bands*dk, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			kv, j := t/seq, t%seq
			base := j*kvDM + kv*dk
			ko := dK[base : base+dk : base+dk]
			vo := dV[base : base+dk : base+dk]
			for d := range dk {
				var sk, sv float32
				//perfscan:ignore PS3010 memory-bound partial reduction; small fraction of backward
				for hb := kv * rep * bands; hb < (kv+1)*rep*bands; hb++ {
					off := hb*seq*dk + j*dk + d
					sk += pk[off]
					sv += pv[off]
				}
				ko[d] = sk
				vo[d] = sv
			}
		}
	})
}

// Each full causal band stores a prefix through its last query row.
func mhaCausalBandRowOffset(band int) int {
	return mhaBwdBandRows * band * (band + 1) / 2
}

// Reduce heads and bands in the original order, omitting each head's
// leading all-zero partials for this key.
func mhaReduceCompactPartials(dK, dV, pk, pv []float32, geo mhaGeo, bands, headRows int) {
	seq, dk, kvDM, rep := geo.sq, geo.dk, geo.kvDM, geo.rep
	parallelWork(geo.heads/rep*seq, rep*bands*dk, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			kv, key := t/seq, t%seq
			base := key*kvDM + kv*dk
			ko, vo := dK[base:][:dk], dV[base:][:dk]
			clear(ko)
			clear(vo)
			first := key / mhaBwdBandRows
			for head := kv * rep; head < (kv+1)*rep; head++ {
				offset := (head*headRows + mhaCausalBandRowOffset(first) + key) * dk
				for band := first; band < bands; band++ {
					kr, vr := pk[offset:][:dk], pv[offset:][:dk]
					for d := range ko {
						ko[d] += kr[d]
						vo[d] += vr[d]
					}
					offset += (band + 1) * mhaBwdBandRows * dk
				}
			}
		}
	})
}

// mhaBwdGemmBand runs the backward pipeline for query rows [i0,i0+iN) of head
// h, writing that band's dQ rows and its dK/dV partials (partK/partV, [sk,dk]).
func mhaBwdGemmBand(q, g, dQ, pack []float32, partK, partV []float32, geo mhaGeo, h, i0, iN int, saved *gptSavedAttention) {
	seq, dk, dm := geo.sq, geo.dk, geo.dm
	accelerated := mhaAcceleratedBand(geo) && iN%16 == 0
	kv := h / geo.rep
	span := dk * seq
	kSections := 3
	if saved.complete() {
		kSections = 2
	}
	kvStride := kSections * span
	parts := pack[kv*kvStride:][:kvStride]
	kt := parts[:span]
	vt := parts[(kSections-2)*span:][:span]
	kh := parts[(kSections-1)*span:]
	if !saved.hasRows(i0) {
		saved = nil
	}
	qOff := h * dk
	if accelerated && mhaBandAccelerateView != nil && seq >= 3072 && seq <= 4096 &&
		mhaBwdGemmBandStrided(q[i0*dm+qOff:], g[i0*dm+qOff:], dQ[i0*dm+qOff:], kt, vt, kh, partK, partV, geo, h, i0, iN, saved) {
		return
	}

	qbP, gbP := getF32Raw(iN*dk), getF32Raw(iN*dk)
	daP := getF32Raw(iN * seq)
	defer putF32(qbP)
	defer putF32(gbP)
	defer putF32(daP)
	qb, gb, da := *qbP, *gbP, *daP
	pStride := seq
	var sb []float32
	if saved != nil {
		sb, pStride = saved.rows(h, i0, iN)
	} else {
		sbP := getF32Raw(iN * seq)
		defer putF32(sbP)
		sb = *sbP
	}

	for r := range iN {
		copy(qb[r*dk:(r+1)*dk], q[(i0+r)*dm+qOff:(i0+r)*dm+qOff+dk])
		copy(gb[r*dk:(r+1)*dk], g[(i0+r)*dm+qOff:(i0+r)*dm+qOff+dk])
	}
	// P (softmax weights, masked columns zero) and dA = dO·Vᵀ. Causal: both
	// gemms skip the band's fully-masked column span (see mhaFwdGemmBand).
	jHi := seq
	if geo.causal {
		jHi = min((i0+iN+15)&^15, seq)
	}
	if saved == nil {
		mhaBandProduct(accelerated, qb, kt, sb, iN, dk, seq, jHi)
		mhaSoftmaxBandF32(sb, geo, h, i0, iN)
	}
	mhaBandProduct(accelerated, gb, vt, da, iN, dk, seq, jHi)
	// dS = scale·P∘(dA − rowdot), rowdot = Σ_j P·dA in f64, on each row's live
	// [jmin,jmax) span; the masked span is explicitly zeroed so the dSᵀ·Q
	// partial gemm adds exactly 0 for it.
	mhaScoreAdjointBand(sb, da, pStride, geo, i0, iN)
	// dQ band = dS·K. Fully masked right-hand rows can be omitted from
	// the contraction if their K values are finite.
	compactDQ := mhaTrimCausalBackward && jHi < seq && !mhaExceptionalF32(kh[jHi*dk:], false)
	// dV and dK outside the band's causal prefix sum only zeros when
	// packed dO and Q are finite.
	live := len(partK) / dk
	if mhaTrimCausalBackward && live == seq && jHi < seq && !mhaExceptionalF32(qb, false) && !mhaExceptionalF32(gb, false) {
		live = jHi
	}
	if live < seq {
		clear(partV[live*dk:])
		clear(partK[live*dk:])
	}
	// Accelerate can consume the transposed views of P/dS directly, and
	// write dQ into this head's columns of the interleaved output. Replay
	// the ordinary products if a result needs the exceptional-value path.
	width := seq
	if compactDQ {
		width = jHi
	}
	if accelerated && mhaBandAccelerateView != nil &&
		mhaBandAccelerateView(da, kh, dQ[i0*dm+qOff:], iN, width, dk, seq, dk, dm, false) &&
		live <= pStride && mhaBandAccelerateView(sb, gb, partV, live, iN, dk, pStride, dk, dk, true) &&
		mhaBandAccelerateView(da, qb, partK, live, iN, dk, seq, dk, dk, true) {
		return
	}

	ptP, dqbP := getF32Raw(2*seq*iN), getF32Raw(iN*dk)
	defer putF32(ptP)
	defer putF32(dqbP)
	dqb := *dqbP
	pt, dat := (*ptP)[:seq*iN], (*ptP)[seq*iN:]
	if compactDQ {
		for r := range iN {
			copy(dat[r*jHi:][:jHi], da[r*seq:][:jHi])
		}
		mhaBandProduct(accelerated, dat, kh, dqb, iN, jHi, dk, dk)
	}
	// Preserve the full contraction when adding the omitted zeros could
	// change the sign of a zero or an exceptional result.
	if !compactDQ || mhaExceptionalF32(dqb, true) {
		mhaBandProduct(accelerated, da, kh, dqb, iN, seq, dk, dk)
	}
	for r := range iN {
		copy(dQ[(i0+r)*dm+qOff:(i0+r)*dm+qOff+dk], dqb[r*dk:(r+1)*dk])
	}
	for r := range iN {
		pr := sb[r*pStride : (r+1)*pStride : (r+1)*pStride]
		dar := da[r*seq : (r+1)*seq : (r+1)*seq]
		for j := range live {
			if j < pStride {
				pt[j*iN+r] = pr[j]
			} else {
				pt[j*iN+r] = 0
			}
			dat[j*iN+r] = dar[j]
		}
	}
	mhaBandProduct(accelerated, pt, gb, partV, live, iN, dk, dk)
	mhaBandProduct(accelerated, dat, qb, partK, live, iN, dk, dk)
}

func mhaScoreAdjointBand(sb, da []float32, pStride int, geo mhaGeo, i0, iN int) {
	seq := geo.sk
	scale := geo.scale
	r := 0
	// Interleave independent reductions while retaining each row's
	// original ascending-key sum. Cached training uses the same prefixes.
	if geo.sq >= 3072 && geo.sk <= 4096 && geo.off == 0 && mhaAcceleratedBand(geo) {
		for ; r+3 < iN; r += 4 {
			n := i0 + r + 1
			p0, p1, p2, p3 := sb[r*pStride:][:n], sb[(r+1)*pStride:][:n+1], sb[(r+2)*pStride:][:n+2], sb[(r+3)*pStride:][:n+3]
			a0, a1, a2, a3 := da[r*seq:][:seq], da[(r+1)*seq:][:seq], da[(r+2)*seq:][:seq], da[(r+3)*seq:][:seq]
			d0, d1, d2, d3 := mhaScoreAdjointDots4(p0, p1, p2, p3, a0, a1, a2, a3)
			mhaApplyScoreAdjoint(p0, a0, d0, scale)
			mhaApplyScoreAdjoint(p1, a1, d1, scale)
			mhaApplyScoreAdjoint(p2, a2, d2, scale)
			mhaApplyScoreAdjoint(p3, a3, d3, scale)
		}
	}
	for ; r < iN; r++ {
		jmin, jmax := geo.bounds(i0 + r)
		pr := sb[r*pStride : (r+1)*pStride : (r+1)*pStride]
		dar := da[r*seq : (r+1)*seq : (r+1)*seq]
		var dot float64
		//perfscan:ignore PS3010 small O(seq) rowdot; five band-gemms dominate
		for j := jmin; j < jmax; j++ {
			dot += float64(pr[j]) * float64(dar[j])
		}
		clear(dar[:jmin])
		mhaApplyScoreAdjoint(pr[jmin:jmax], dar[jmin:], dot, scale)
	}
}

func mhaApplyScoreAdjoint(p, da []float32, dot, scale float64) {
	for j := range p {
		da[j] = float32(scale * float64(p[j]) * (float64(da[j]) - dot))
	}
	clear(da[len(p):])
}

func mhaScoreAdjointDots4(p0, p1, p2, p3, a0, a1, a2, a3 []float32) (float64, float64, float64, float64) {
	n := len(p0)
	p1, p2, p3 = p1[:n+1], p2[:n+2], p3[:n+3]
	a0, a1, a2, a3 = a0[:n], a1[:n+1], a2[:n+2], a3[:n+3]
	var d0, d1, d2, d3 float64
	for j := range p0 {
		d0 += float64(p0[j]) * float64(a0[j])
		d1 += float64(p1[j]) * float64(a1[j])
		d2 += float64(p2[j]) * float64(a2[j])
		d3 += float64(p3[j]) * float64(a3[j])
	}
	d1 += float64(p1[n]) * float64(a1[n])
	d2 += float64(p2[n]) * float64(a2[n])
	d2 += float64(p2[n+1]) * float64(a2[n+1])
	d3 += float64(p3[n]) * float64(a3[n])
	d3 += float64(p3[n+1]) * float64(a3[n+1])
	d3 += float64(p3[n+2]) * float64(a3[n+2])
	return d0, d1, d2, d3
}

// Feed the original query and cotangent rows to Accelerate using their
// physical strides. A rejected product leaves the packed replay path in
// charge of all three gradients.
func mhaBwdGemmBandStrided(q, g, dQ, kt, vt, kh, partK, partV []float32, geo mhaGeo, h, i0, iN int, saved *gptSavedAttention) bool {
	seq, dk, dm := geo.sq, geo.dk, geo.dm
	jHi := min((i0+iN+15)&^15, seq)
	live := len(partK) / dk
	compact := saved == nil && seq >= 4096 && live <= jHi
	stride := seq
	if compact {
		stride = jHi
	}
	var sb []float32
	pStride := stride
	if saved != nil {
		sb, pStride = saved.rows(h, i0, iN)
	} else {
		p := getF32Raw(iN * pStride)
		defer putF32(p)
		sb = *p
		if !mhaScoreProbabilities(q, kt, sb, geo, h, i0, iN, jHi, pStride) {
			return false
		}
	}
	if live > pStride {
		return false
	}
	daP := getF32Raw(iN * stride)
	defer putF32(daP)
	da := *daP
	if !mhaBandAccelerateView(g, vt, da, iN, dk, jHi, dm, seq, stride, false) {
		return false
	}
	band := geo
	band.sk = stride
	mhaScoreAdjointBand(sb, da, pStride, band, i0, iN)
	width := seq
	if jHi < seq && !mhaExceptionalF32(kh[jHi*dk:], false) {
		width = jHi
	}
	// A nonfinite key in the omitted suffix needs the full contraction.
	// The packed replay keeps those keys and the corresponding zero scores.
	if width > stride {
		return false
	}
	return mhaBandAccelerateView(da, kh, dQ, iN, width, dk, stride, dk, dm, false) &&
		mhaBandAccelerateView(sb, g, partV, live, iN, dk, pStride, dm, dk, true) &&
		mhaBandAccelerateView(da, q, partK, live, iN, dk, stride, dm, dk, true)
}

// mhaBwdScratch is the per-worker scratch of one backward head pass.
type mhaBwdScratch struct {
	a, dA, dqRow []float64
}

// mhaBwdHead runs the backward for query head h: writes head h's dQ columns
// and ACCUMULATES (+=, ascending i) its dK/dV contributions into the seq×dk
// f64 buffers dkAcc/dvAcc. f64 accumulation throughout (§V10).
func mhaBwdHead[T float32 | float64](q, k, v, g, dQ []T, dkAcc, dvAcc []float64, sc *mhaBwdScratch, geo mhaGeo, h int, isF32 bool, kernels *mhaVectorKernels[T]) {
	seq, dk, dm, kvDM := geo.sq, geo.dk, geo.dm, geo.kvDM
	causal, window, scale, slopes := geo.causal, geo.window, geo.scale, geo.slopes
	kvOff := (h / geo.rep) * dk
	qOff := h * dk
	dA, dqRow := sc.dA, sc.dqRow
	//perfscan:ignore PS3043,PS3046 false-positive: dS depends on i via recomputed a[j] | dV reduction over query rows; axis not hoistable
	for i := range seq {
		jmax := seq
		if causal {
			jmax = i + 1
		}
		jmin := 0
		if window > 0 {
			if lo := i - window + 1; lo > 0 {
				jmin = lo
			}
		}
		qBase := i*dm + qOff
		qr := q[qBase : qBase+dk : qBase+dk]
		gr := g[qBase : qBase+dk : qBase+dk]
		a := geo.savedF64.row(h, i)
		if a == nil {
			a = sc.a
			m := math.Inf(-1)
			if kernels != nil {
				m = kernels.scoreRow(a, q[qBase:qBase+dk], k, geo, jmin, jmax, kvOff)
			} else {
				for j := jmin; j < jmax; j++ {
					kBase := j*kvDM + kvOff
					kr := k[kBase : kBase+dk : kBase+dk]
					var s float64
					if isF32 {
						//perfscan:ignore PS3073 dot4T only on non-perf/seq<16 f32 backward; gemm otherwise
						s = dot4T(qr, kr)
					} else {
						//perfscan:ignore PS3010 f64 backward score kept sequential-dot for ulp parity
						for d, qv := range qr {
							s += float64(qv) * float64(kr[d])
						}
					}
					s *= scale
					if slopes != nil {
						//perfscan:ignore PS3014 ALiBi relative-position bias; algorithmically required
						s += slopes[h] * float64(j-i)
					}
					a[j] = s
					if s > m {
						m = s
					}
				}
			}
			weights := a[jmin:jmax]
			sum := simd.ExpSumF64Exact(weights, weights, m)
			divideAttentionRow(weights, sum)
		}
		var dot float64
		// FOUR KEYS PER PASS OVER THE GRADIENT ROW. gr does not vary with j, so the row-at-a-time
		// form re-streams it once per key, and each key's dav is a dk-term reduction into a single
		// accumulator — the two costs this loop is made of. Four keys read gr once and run four
		// independent dav chains. BIT-IDENTICAL: every dvAcc element still takes the same single
		// addition, every dav still sums over the same ascending d into its own accumulator, and
		// dot still accumulates in ascending j.
		jj := jmin
		//perfscan:ignore PS3076 already 4-key register-blocked (swept optimum); wider spills
		for ; jj+3 < jmax; jj += 4 {
			b0 := jj*kvDM + kvOff
			if kernels != nil {
				kernels.values(&v[b0], &g[qBase], &dvAcc[jj*dk], &dA[jj], dk, kvDM, a[jj], a[jj+1], a[jj+2], a[jj+3])
				for j := jj; j < jj+4; j++ {
					dot += dA[j] * a[j]
				}
				continue
			}
			b1, b2, b3 := b0+kvDM, b0+2*kvDM, b0+3*kvDM
			v0 := v[b0 : b0+dk : b0+dk]
			v1 := v[b1 : b1+dk : b1+dk]
			v2 := v[b2 : b2+dk : b2+dk]
			v3 := v[b3 : b3+dk : b3+dk]
			e0 := jj * dk
			dv0 := dvAcc[e0 : e0+dk : e0+dk]
			dv1 := dvAcc[e0+dk : e0+2*dk : e0+2*dk]
			dv2 := dvAcc[e0+2*dk : e0+3*dk : e0+3*dk]
			dv3 := dvAcc[e0+3*dk : e0+4*dk : e0+4*dk]
			a0, a1, a2, a3 := a[jj], a[jj+1], a[jj+2], a[jj+3]
			var s0, s1, s2, s3 float64
			for d, gv := range gr {
				gid := float64(gv)
				dv0[d] += a0 * gid
				dv1[d] += a1 * gid
				dv2[d] += a2 * gid
				dv3[d] += a3 * gid
				s0 += gid * float64(v0[d])
				s1 += gid * float64(v1[d])
				s2 += gid * float64(v2[d])
				s3 += gid * float64(v3[d])
			}
			//perfscan:ignore PS3010 4-element fixed combine of jammed partials; trivial
			for o, sv := range [4]float64{s0, s1, s2, s3} {
				dA[jj+o] = sv
				dot += sv * a[jj+o]
			}
		}
		//perfscan:ignore PS3053 <4 remainder of 4-key-jammed dav loop
		for j := jj; j < jmax; j++ {
			kvBase := j*kvDM + kvOff
			vr := v[kvBase : kvBase+dk : kvBase+dk]
			dvr := dvAcc[j*dk : j*dk+dk : j*dk+dk]
			aj := a[j]
			var dav float64
			for d, gv := range gr {
				gid := float64(gv)
				dvr[d] += aj * gid
				dav += gid * float64(vr[d])
			}
			dA[j] = dav
			dot += dav * aj
		}
		for d := range dqRow {
			dqRow[d] = 0
		}
		dq := dqRow[:dk]
		// FOUR KEYS PER PASS AGAIN, and here the shared operands are BOTH accumulator and input:
		// dq is loaded and stored once per pass instead of once per key, and the query element is
		// read once for four dkAcc rows. BIT-IDENTICAL: dq[d] takes the same four additions in the
		// same ascending j, only held in a register between them.
		jd := jmin
		for ; jd+3 < jmax; jd += 4 {
			d0 := scale * a[jd] * (dA[jd] - dot)
			d1 := scale * a[jd+1] * (dA[jd+1] - dot)
			d2 := scale * a[jd+2] * (dA[jd+2] - dot)
			d3 := scale * a[jd+3] * (dA[jd+3] - dot)
			b0 := jd*kvDM + kvOff
			if kernels != nil {
				kernels.keys(&k[b0], &q[qBase], &dq[0], &dkAcc[jd*dk], dk, kvDM, d0, d1, d2, d3)
				continue
			}
			b1, b2, b3 := b0+kvDM, b0+2*kvDM, b0+3*kvDM
			k0 := k[b0 : b0+dk : b0+dk]
			k1 := k[b1 : b1+dk : b1+dk]
			k2 := k[b2 : b2+dk : b2+dk]
			k3 := k[b3 : b3+dk : b3+dk]
			e0 := jd * dk
			dk0 := dkAcc[e0 : e0+dk : e0+dk]
			dk1 := dkAcc[e0+dk : e0+2*dk : e0+2*dk]
			dk2 := dkAcc[e0+2*dk : e0+3*dk : e0+3*dk]
			dk3 := dkAcc[e0+3*dk : e0+4*dk : e0+4*dk]
			for d := range dq {
				qd := float64(qr[d])
				t := dq[d]
				t += d0 * float64(k0[d])
				t += d1 * float64(k1[d])
				t += d2 * float64(k2[d])
				t += d3 * float64(k3[d])
				dq[d] = t
				dk0[d] += d0 * qd
				dk1[d] += d1 * qd
				dk2[d] += d2 * qd
				dk3[d] += d3 * qd
			}
		}
		//perfscan:ignore PS1007,PS3049 <4 remainder; main loop already register-hoists dq | <4 remainder of 4-key-jammed dq loop
		for j := jd; j < jmax; j++ {
			dS := scale * a[j] * (dA[j] - dot)
			kvBase := j*kvDM + kvOff
			kr := k[kvBase : kvBase+dk : kvBase+dk]
			dkr := dkAcc[j*dk : j*dk+dk : j*dk+dk]
			for d, kvv := range kr {
				dq[d] += dS * float64(kvv)
				dkr[d] += dS * float64(qr[d])
			}
		}
		or := dQ[qBase : qBase+dk : qBase+dk]
		for d := range or {
			or[d] = T(dqRow[d])
		}
	}
}

// mhaBwd is the typed attention backward over raw slices (§T602), f64 scratch
// accumulation (§V10). Parallelism (the §T599 kvHeads-task scheme starved a
// 16-thread machine at kv_heads=4 — measured 4.3× slower than the forward):
//
//   - ONE TASK PER QUERY HEAD, each accumulating into its own seq×dk dK/dV
//     partial (pooled, zeroed), then a second parallel pass reduces each KV
//     group's rep partials in ascending-head order. For rep==1 the reduction
//     is a plain copy, so results are IDENTICAL to the old per-group scheme.
//     For rep>1 the per-head partials regroup the (head, i) fold — inside the
//     f32 parity budget, NOT the f64 one, so:
//   - f64 GQA (rep>1) keeps the exact old order: one task per KV group whose
//     rep heads share the group's accumulators sequentially.
func mhaBwd[T float32 | float64](q, k, v, g, dQ, dK, dV []T, geo mhaGeo) {
	seq, dk, kvDM, rep := geo.sq, geo.dk, geo.kvDM, geo.rep
	heads := geo.heads
	kvHeads := heads / rep
	_, isF32 := any(q).([]float32) // dot4 + partial regrouping fit the f32 budget only
	kernels := mhaSelectBackwardKernels(q, k, v, g, geo)

	if rep > 1 && !isF32 {
		// f64 GQA: per-group tasks, rep heads accumulate sequentially — ref's order.
		parallelWork(kvHeads, rep*seq*seq*dk, func(glo, ghi int) {
			sc := &mhaBwdScratch{a: make([]float64, seq), dA: make([]float64, seq), dqRow: make([]float64, dk)}
			//perfscan:ignore PS6008 per-worker scratch once per chunk; negligible vs backward
			dkAcc := make([]float64, seq*dk)
			//perfscan:ignore PS6008 per-worker scratch once per chunk; negligible vs backward
			dvAcc := make([]float64, seq*dk)
			for kv := glo; kv < ghi; kv++ {
				kvOff := kv * dk
				for x := range dkAcc {
					dkAcc[x] = 0
					dvAcc[x] = 0
				}
				for hr := range rep {
					mhaBwdHead(q, k, v, g, dQ, dkAcc, dvAcc, sc, geo, kv*rep+hr, false, kernels)
				}
				for j := range seq {
					dkr := dkAcc[j*dk : j*dk+dk : j*dk+dk]
					dvr := dvAcc[j*dk : j*dk+dk : j*dk+dk]
					ko := dK[j*kvDM+kvOff : j*kvDM+kvOff+dk : j*kvDM+kvOff+dk]
					vo := dV[j*kvDM+kvOff : j*kvDM+kvOff+dk : j*kvDM+kvOff+dk]
					for d := range dkr {
						ko[d] = T(dkr[d])
						vo[d] = T(dvr[d])
					}
				}
			}
		})
		return
	}

	part := heads * seq * dk
	partK := getF64(2 * part) // zeroed; [h*seq*dk] dK partials, then dV partials
	defer putF64(partK)
	pk, pv := (*partK)[:part], (*partK)[part:]
	parallelWork(heads, seq*seq*dk, func(hlo, hhi int) {
		sc := &mhaBwdScratch{a: make([]float64, seq), dA: make([]float64, seq), dqRow: make([]float64, dk)}
		for h := hlo; h < hhi; h++ {
			mhaBwdHead(q, k, v, g, dQ, pk[h*seq*dk:(h+1)*seq*dk], pv[h*seq*dk:(h+1)*seq*dk], sc, geo, h, isF32, kernels)
		}
	})
	mhaReduceHeadPartials(dK, dV, pk, pv, geo)
}

func mhaReduceHeadPartials[T float32 | float64](dK, dV []T, pk, pv []float64, geo mhaGeo) {
	seq, dk, kvDM, rep := geo.sq, geo.dk, geo.kvDM, geo.rep
	kvHeads := geo.heads / rep
	// Reduce each KV group's rep head-partials (ascending head — the old
	// accumulation's head order) into dK/dV. Row-parallel; disjoint outputs.
	parallelWork(kvHeads*seq, rep*dk, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			kv, j := t/seq, t%seq
			kvOff := kv * dk
			base := j*kvDM + kvOff
			ko := dK[base : base+dk : base+dk]
			vo := dV[base : base+dk : base+dk]
			h0 := kv * rep
			k0 := pk[h0*seq*dk+j*dk : h0*seq*dk+j*dk+dk : h0*seq*dk+j*dk+dk]
			v0 := pv[h0*seq*dk+j*dk : h0*seq*dk+j*dk+dk : h0*seq*dk+j*dk+dk]
			if rep == 1 {
				for d := range ko {
					ko[d] = T(k0[d])
					vo[d] = T(v0[d])
				}
				continue
			}
			for d := range ko {
				sk, sv := k0[d], v0[d]
				//perfscan:ignore PS3010 low-trip (rep) strided partial reduction; memory-bound
				for hr := 1; hr < rep; hr++ {
					off := (h0+hr)*seq*dk + j*dk + d
					sk += pk[off]
					sv += pv[off]
				}
				ko[d] = T(sk)
				vo[d] = T(sv)
			}
		}
	})
}

func init() {
	std.add(backend.OpMHA, tensor.F32, mhaKernelCPU)
	std.add(backend.OpMHA, tensor.F64, mhaKernelCPU)
	std.add(backend.OpMHABackward, tensor.F32, mhaBackwardKernelCPU)
	std.add(backend.OpMHABackward, tensor.F64, mhaBackwardKernelCPU)
}

type mhaVectorKernels[T float32 | float64] struct {
	keys           func(k, q *T, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)
	values         func(v, grad *T, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)
	scores         func(q, k *T, scores *float64, dk, stride, count int)
	weightedValues func(out, values *T, weights *float64, dk, stride, count int)
	pairedForward  func(q, k, v, out []T, geo mhaGeo)
	grouped        bool
}

var mhaF32Vector *mhaVectorKernels[float32]
var mhaF64Vector *mhaVectorKernels[float64]

func mhaSelectBackwardKernels[T float32 | float64](q, k, v, g []T, geo mhaGeo) *mhaVectorKernels[T] {
	seq, dk := geo.sq, geo.dk
	if (mhaF32Vector == nil && mhaF64Vector == nil) || seq < 128 || dk < 16 || dk%4 != 0 || geo.slopes != nil || !(geo.scale > 0 && geo.scale <= 1) {
		return nil
	}
	q, g = q[:seq*geo.dm], g[:seq*geo.dm]
	k, v = k[:seq*geo.kvDM], v[:seq*geo.kvDM]
	switch q := any(q).(type) {
	case []float32:
		if mhaF32Vector != nil && mhaFiniteInputs(q, any(k).([]float32), any(v).([]float32), any(g).([]float32)) {
			return any(mhaF32Vector).(*mhaVectorKernels[T])
		}
	case []float64:
		if mhaF64Vector != nil && mhaBoundedF64Inputs(q, any(k).([]float64), any(v).([]float64), any(g).([]float64)) {
			return any(mhaF64Vector).(*mhaVectorKernels[T])
		}
	}
	return nil
}

// This bound leaves exponent headroom for dot products and backward reductions
// involving three input factors, even at the largest addressable shapes.
func mhaBoundedF64Inputs(inputs ...[]float64) bool {
	const limit = 0x1p128
	for _, input := range inputs {
		for _, x := range input {
			if !(x >= -limit && x <= limit) {
				return false
			}
		}
	}
	return true
}

func mhaFiniteInputs(inputs ...[]float32) bool {
	for _, input := range inputs {
		if !simd.AllFiniteF32(input) {
			return false
		}
	}
	return true
}

func (kernels *mhaVectorKernels[T]) scoreRow(scores []float64, q, k []T, geo mhaGeo, jmin, jmax, kvOff int) float64 {
	count := (jmax - jmin) &^ 3
	if count != 0 {
		kernels.scores(&q[0], &k[jmin*geo.kvDM+kvOff], &scores[jmin], geo.dk, geo.kvDM, count)
	}
	for j := jmin + count; j < jmax; j++ {
		base := j*geo.kvDM + kvOff
		key := k[base:][:geo.dk]
		if kernels.grouped {
			scores[j] = dot4T(q, key)
		} else {
			var sum float64
			for d, x := range q {
				sum += float64(x) * float64(key[d])
			}
			scores[j] = sum
		}
	}
	return scaleAttentionScores(scores[jmin:jmax], geo.scale)
}
