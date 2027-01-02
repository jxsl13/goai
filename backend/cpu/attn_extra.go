package cpu

import (
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// ropeFreqKey identifies a RoPE inverse-frequency table by the ONLY inputs that shape
// it: the rotary dim and the base/interpolation/YaRN parameters. It deliberately omits
// PosOffset (which changes every decode step) and the xPos fields (a separate ζ scaling),
// so the cache hits across a whole generation instead of missing on every token.
type ropeFreqKey struct {
	hd                                                                 int
	base, posScale, yarnScale, yarnOrigCtx, yarnBetaFast, yarnBetaSlow float64
}

type ropeFreqEntry struct {
	inv    []float64
	posDiv float64
}

// ropeFreqCache memoizes RoPEFreqs across calls. The inverse frequencies are constant
// for a model, but ropeApplyKernel ran the make([]float64) + math.Pow loop for Q and K
// in every layer of every token (~4% of Gemma decode CPU + 400k allocs/token). The
// cached slice is READ-ONLY (ropeApply only reads inv), so sharing it is safe; sync.Map
// handles the concurrent prefill workers, and duplicate misses store the same value.
var ropeFreqCache sync.Map // ropeFreqKey → ropeFreqEntry

// ropeFreqKeyOf builds the inverse-frequency-table key (the params that shape inv/posDiv).
func ropeFreqKeyOf(hd int, pr backend.RoPEAttrs) ropeFreqKey {
	d := pr.WithDefaults()
	return ropeFreqKey{hd, d.Base, d.PosScale, d.YaRNScale, d.YaRNOrigCtx, d.YaRNBetaFast, d.YaRNBetaSlow}
}

// cachedRoPEFreqs returns the memoized RoPEFreqs result (+ its key), computing and caching on a miss.
func cachedRoPEFreqs(hd int, pr backend.RoPEAttrs) ([]float64, float64, ropeFreqKey) {
	key := ropeFreqKeyOf(hd, pr)
	if v, ok := ropeFreqCache.Load(key); ok {
		e := v.(ropeFreqEntry)
		return e.inv, e.posDiv, key
	}
	inv, posDiv := backend.RoPEFreqs(hd, pr)
	ropeFreqCache.Store(key, ropeFreqEntry{inv, posDiv})
	return inv, posDiv, key
}

// ropeTrigKey identifies a cos/sin ROW by (frequency-table key, ABSOLUTE position n). Keying
// on the absolute position — not a (PosOffset, seq) block — bounds the cache by context length
// and hits across a token's Q and K at every layer (all share PosOffset), instead of leaking a
// fresh entry per decode step the way a block key would.
type ropeTrigKey struct {
	fk ropeFreqKey
	n  int
}

type ropeTrigEntry struct{ cs, sn []float64 }

// ropeTrigCache memoizes the per-position cos/sin rows. The whole [seq × half] matrix was
// recomputed (math.Cos/Sin) on every Execute even though it depends only on (position, freq
// table). Rows are write-once, read-only (ropeApply only reads cs/sn), so sharing is safe;
// concurrent prefill workers may duplicate-fill a row with identical values. BIT-EXACT: pure
// memoization of math.Cos(pos·th)/math.Sin(pos·th).
var ropeTrigCache sync.Map // ropeTrigKey → ropeTrigEntry

// cachedRoPETrig returns the memoized cos/sin row for absolute position n (pos = n/posDiv),
// computing and caching on a miss. The returned slices are READ-ONLY.
func cachedRoPETrig(fk ropeFreqKey, n int, pos float64, inv []float64) ([]float64, []float64) {
	if v, ok := ropeTrigCache.Load(ropeTrigKey{fk, n}); ok {
		e := v.(ropeTrigEntry)
		return e.cs, e.sn
	}
	cs := make([]float64, len(inv))
	sn := make([]float64, len(inv))
	for i, th := range inv {
		a := pos * th
		sn[i], cs[i] = math.Sincos(a)
	}
	ropeTrigCache.Store(ropeTrigKey{fk, n}, ropeTrigEntry{cs, sn})
	return cs, sn
}

// Typed parallel kernels for the remaining attention-family ops (§T610, closing
// the last ref≡cpu rows of the T606 matrix): FlashAttention-2 forward and RetNet
// retention forward/backward. Same semantics and per-element accumulation order
// as backend/ref; f64 accumulation (§V10); ulps parity standard (§T596's V9
// note). Retention's γ^(n−m) decays come from a precomputed table filled with
// the SAME math.Pow calls ref makes — identical values, O(L) instead of O(L²)
// pow evaluations.

func flashAttnKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: flashattn wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	if q.Ndim() != 2 || k.Ndim() != 2 || v.Ndim() != 2 {
		return nil, fmt.Errorf("cpu: flashattn needs rank-2 [seq,dmodel]")
	}
	seq, dm := q.Shape()[0], q.Shape()[1]
	pa, _ := attrs.(backend.AttnAttrs)
	pa = pa.WithDefaults()
	heads := pa.Heads
	if heads <= 0 || dm%heads != 0 {
		return nil, fmt.Errorf("cpu: flashattn dmodel %d not divisible by heads %d", dm, heads)
	}
	dk := dm / heads
	kvHeads := pa.KVHeads
	if kvHeads <= 0 || heads%kvHeads != 0 {
		return nil, fmt.Errorf("cpu: flashattn heads %d not divisible by kv_heads %d", heads, kvHeads)
	}
	rep, dkv := heads/kvHeads, kvHeads*dk
	if k.Shape()[0] != seq || !v.Shape().Equal(k.Shape()) || k.Shape()[1] != dkv {
		return nil, fmt.Errorf("cpu: flashattn needs Q [seq,%d], K,V [seq,%d] (sq==sk), got %v/%v/%v", dm, dkv, q.Shape(), k.Shape(), v.Shape())
	}
	causal := pa.Causal
	block := pa.Block
	if block <= 0 {
		block = seq
	}
	scale := 1 / math.Sqrt(float64(dk))
	out := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
	if q.Dtype() == tensor.F64 {
		flashAttnTyped(q.Contiguous().Storage().F64(), k.Contiguous().Storage().F64(),
			v.Contiguous().Storage().F64(), out.Storage().F64(), seq, dm, dk, dkv, rep, heads, block, causal, scale)
	} else {
		flashAttnTyped(q.Contiguous().Storage().F32(), k.Contiguous().Storage().F32(),
			v.Contiguous().Storage().F32(), out.Storage().F32(), seq, dm, dk, dkv, rep, heads, block, causal, scale)
	}
	return []*tensor.Tensor{out}, nil
}

// flashAttnTyped streams key/value blocks with the FA-2 online softmax, one
// parallel task per (head, query row) — each row's running (m, ℓ, O) is local.
func flashAttnTyped[T float32 | float64](q, k, v, out []T, seq, dm, dk, dkv, rep, heads, block int, causal bool, scale float64) {
	_, isF32 := any(q).([]float32) // dot4 reassociation fits the f32 budget only
	parallelWork(heads*seq, seq*dk, func(lo, hi int) {
		//perfscan:ignore PS6008 per-task scratch alloc, reused across chunk rows
		acc := make([]float64, dk)
		//perfscan:ignore PS6008 per-task scratch alloc, reused across chunk
		pv := make([]float64, dk) // per-block Σ p·V, keeps acc's corr·acc+pv order
		//perfscan:ignore PS6008 per-task scratch alloc, reused across chunk
		p := make([]float64, block)
		for t := lo; t < hi; t++ {
			h, i := t/seq, t%seq
			qOff := h * dk
			kvOff := (h / rep) * dk
			qBase := i*dm + qOff
			qr := q[qBase : qBase+dk : qBase+dk]
			jmax := seq
			if causal {
				jmax = i + 1
			}
			m := math.Inf(-1)
			l := 0.0
			for d := range dk {
				acc[d] = 0
			}
			//perfscan:ignore PS3051 FA block-streaming loop; core algo already optimal
			for j0 := 0; j0 < jmax; j0 += block {
				j1 := min(j0+block, jmax)
				mBlk := math.Inf(-1)
				if isF32 {
					// Unroll-and-jam the QKᵀ score GEMV over the free key index j:
					// 4 independent accumulators for keys j..j+3 share each qr[d]
					// load (4× fewer Q loads), and each accumulates serially over d
					// — the ref accumulation order, so this is STRICTLY closer to ref
					// than the previous dot4T (rides the same FlashAttn f32 budget).
					j := j0
					//perfscan:ignore PS3076 QKt key loop already 4-way unroll-jammed
					for ; j+4 <= j1; j += 4 {
						b0 := j*dkv + kvOff
						kr0 := k[b0 : b0+dk : b0+dk]
						b1 := b0 + dkv
						kr1 := k[b1 : b1+dk : b1+dk]
						b2 := b1 + dkv
						kr2 := k[b2 : b2+dk : b2+dk]
						b3 := b2 + dkv
						kr3 := k[b3 : b3+dk : b3+dk]
						var a0, a1, a2, a3 float64
						//perfscan:ignore PS3010 inner dot already 4-accumulator jam, f64 ref order
						for d, qv := range qr {
							f := float64(qv)
							a0 += f * float64(kr0[d])
							a1 += f * float64(kr1[d])
							a2 += f * float64(kr2[d])
							a3 += f * float64(kr3[d])
						}
						s0, s1, s2, s3 := a0*scale, a1*scale, a2*scale, a3*scale
						p[j-j0], p[j-j0+1], p[j-j0+2], p[j-j0+3] = s0, s1, s2, s3
						if s0 > mBlk {
							mBlk = s0
						}
						if s1 > mBlk {
							mBlk = s1
						}
						if s2 > mBlk {
							mBlk = s2
						}
						if s3 > mBlk {
							mBlk = s3
						}
					}
					for ; j < j1; j++ {
						kBase := j*dkv + kvOff
						kr := k[kBase : kBase+dk : kBase+dk]
						var s float64
						//perfscan:ignore PS3010 tail dot remainder, ref-order f64, negligible
						for d, qv := range qr {
							s += float64(qv) * float64(kr[d])
						}
						s *= scale
						p[j-j0] = s
						if s > mBlk {
							mBlk = s
						}
					}
				} else {
					// FOUR KEYS PER PASS OVER THE QUERY ROW. Each score is a dk-term reduction into
					// one accumulator, so the loop is bound by the latency of a dependent add
					// chain; four keys give four chains that interleave and load each query element
					// once. This is the UNMASKED block of the flash kernel, where every key in the
					// block is live, so no uniformity test is needed — the causal edge blocks keep
					// the branch above.
					//
					// Bit-identical: each score sums its own terms in ascending d into its own
					// accumulator, and the scale and the running block maximum are applied in
					// ascending j.
					j := j0
					//perfscan:ignore PS3066,PS3076 F64 serial dot is the F64 reference oracle | F64 else-branch deliberately serial for parity
					for ; j+3 < j1; j += 4 {
						b0 := j*dkv + kvOff
						k0 := k[b0 : b0+dk : b0+dk]
						b1 := b0 + dkv
						k1 := k[b1 : b1+dk : b1+dk]
						b2 := b1 + dkv
						k2 := k[b2 : b2+dk : b2+dk]
						b3 := b2 + dkv
						k3 := k[b3 : b3+dk : b3+dk]
						var s0, s1, s2, s3 float64
						//perfscan:ignore PS3010 block softmax already routed through simd.ExpSumF64
						for d, qv := range qr {
							q := float64(qv)
							s0 += q * float64(k0[d])
							s1 += q * float64(k1[d])
							s2 += q * float64(k2[d])
							s3 += q * float64(k3[d])
						}
						for o, sv := range [4]float64{s0, s1, s2, s3} {
							sv *= scale
							p[j+o-j0] = sv
							if sv > mBlk {
								mBlk = sv
							}
						}
					}
					for ; j < j1; j++ {
						kBase := j*dkv + kvOff
						kr := k[kBase : kBase+dk : kBase+dk]
						var s float64
						//perfscan:ignore PS3010 P.V already 2-way unroll-jammed, bit-exact
						for d, qv := range qr {
							s += float64(qv) * float64(kr[d])
						}
						s *= scale
						p[j-j0] = s
						if s > mBlk {
							mBlk = s
						}
					}
				}
				mNew := m
				if mBlk > mNew {
					mNew = mBlk
				}
				corr := math.Exp(m - mNew)
				// vectorize the block softmax exp (was scalar math.Exp per key) — the last
				// attention path not routed through the SIMD exp band; MHA/OpSoftmax already
				// use ExpSumF64. In-place (dst==src) is safe: the 4-lane load precedes the
				// store of the same 4. Rides the FlashAttn ulp tolerance (mha_test 5e-5 F32).
				pSum := simd.ExpSumF64(p[:j1-j0], p[:j1-j0], mNew)
				l = corr*l + pSum
				// Key-outer/d-inner Σ p·V over the pv scratch: V is read along its
				// contiguous rows (was stride dkv); each pv[d] still sums ascending
				// j and acc[d] = corr·acc[d]+pv[d] keeps the FA-2 update's exact
				// operand order, so the result is unchanged.
				for d := range pv {
					pv[d] = 0
				}
				// 2-way unroll-and-jam over the key index j: each pv[d] takes its j
				// then j+1 contribution as two separate roundings in ascending-j order
				// (s := pv[d]+p0·v0; pv[d] = s+p1·v1), so every value is bit-identical
				// to the scalar loop — while halving the pv[] read-modify-write trips
				// and giving two independent V-load streams. Same transform already
				// shipped and A/B'd in mhaFwd's key loop.
				j := j0
				for ; j+2 <= j1; j += 2 {
					p0 := p[j-j0]
					p1 := p[j+1-j0]
					vb0 := j*dkv + kvOff
					vr0 := v[vb0 : vb0+dk : vb0+dk]
					vr1 := v[vb0+dkv : vb0+dkv+dk : vb0+dkv+dk]
					for d, vv0 := range vr0 {
						s := pv[d] + p0*float64(vv0)
						pv[d] = s + p1*float64(vr1[d])
					}
				}
				for ; j < j1; j++ {
					pj := p[j-j0]
					vBase := j*dkv + kvOff
					vr := v[vBase : vBase+dk : vBase+dk]
					for d, vv := range vr {
						//perfscan:ignore PS3017 ropeGeom O(1) validation/setup, cold
						pv[d] += pj * float64(vv)
					}
				}
				for d := range acc {
					acc[d] = corr*acc[d] + pv[d]
				}
				m = mNew
			}
			or := out[qBase : qBase+dk : qBase+dk]
			//perfscan:ignore PS5001 FA /l norm O(seq.dk), negligible vs O(seq2.dk) body
			for d := range or {
				or[d] = T(acc[d] / l)
			}
		}
	})
}

// ropeGeom validates a RoPE input and returns (seq, width, heads, half).
// Shared by forward and backward — identical constraints to ref's kernels.
func ropeGeom(t *tensor.Tensor, pr backend.RoPEAttrs) (seq, width, heads, half int, err error) {
	if t.Ndim() != 2 {
		return 0, 0, 0, 0, fmt.Errorf("cpu: rope needs [seq,width], got %v", t.Shape())
	}
	seq, width = t.Shape()[0], t.Shape()[1]
	heads = pr.Heads
	if heads <= 0 {
		heads = 1
	}
	if width%heads != 0 {
		return 0, 0, 0, 0, fmt.Errorf("cpu: rope width %d not divisible by heads %d", width, heads)
	}
	hd := width / heads
	if hd%2 != 0 {
		return 0, 0, 0, 0, fmt.Errorf("cpu: rope head dim %d must be even", hd)
	}
	return seq, width, heads, hd / 2, nil
}

// ropeKernelCPU is the typed rotary-embedding forward (§R28 rotate_half, ref
// semantics: PI/YaRN via backend.RoPEFreqs, xPos via backend.XPosScales,
// PosOffset). ref recomputes math.Cos/Sin for every (row, head, pair) — the
// angle only depends on (row, pair), so this kernel computes each row's
// cos/sin (and xPos pow) table ONCE and reuses it across all heads, and runs
// on concrete []T storage instead of AtF64/SetF64 interface arithmetic
// (§T602 pattern). Same expressions per element → parity within ulps (§V9).
func ropeKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("cpu: rope wants 1 input, got %d", len(in))
	}
	return ropeApplyKernel(ctx, in[0], attrs, false)
}

// ropeBackwardKernelCPU is the RoPE gradient: the inverse (angle→−angle)
// rotation of the upstream g, with the xPos scale applied BEFORE the rotation
// (mirroring ref's ropeBackwardKernel exactly).
func ropeBackwardKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("cpu: rope-backward wants 1 input, got %d", len(in))
	}
	return ropeApplyKernel(ctx, in[0], attrs, true)
}

func ropeApplyKernel(ctx *backend.Context, q *tensor.Tensor, attrs backend.Attrs, backward bool) ([]*tensor.Tensor, error) {
	pr, _ := attrs.(backend.RoPEAttrs)
	seq, width, heads, half, err := ropeGeom(q, pr)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
	if err := ropeTo(q, out, pr, seq, width, heads, half, backward); err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

func ropeIntoKernel(ctx *backend.Context, in, outputs []*tensor.Tensor, attrs backend.Attrs) error {
	if len(in) != 1 {
		return fmt.Errorf("cpu: rope wants 1 input, got %d", len(in))
	}
	q := in[0]
	pr, _ := attrs.(backend.RoPEAttrs)
	seq, width, heads, half, err := ropeGeom(q, pr)
	if err != nil {
		return err
	}
	if len(outputs) != 1 || outputs[0] == nil {
		return fmt.Errorf("cpu: rope into requires one output")
	}
	out := outputs[0]
	if out.Dtype() != q.Dtype() || !out.Shape().Equal(q.Shape()) ||
		!out.IsContiguous() || out.Offset() != 0 || out.Device().Kind() != ctx.Device().Kind() {
		return fmt.Errorf("cpu: rope into needs a dense output matching the input shape and dtype")
	}
	return ropeTo(q, out, pr, seq, width, heads, half, false)
}

func ropeTo(q, out *tensor.Tensor, pr backend.RoPEAttrs, seq, width, heads, half int, backward bool) error {
	if pr.Profile != nil {
		inv, gain, err := pr.Profile.Frequencies(2*half, pr.Base)
		if err != nil {
			return err
		}
		qc := q.Contiguous()
		switch q.Dtype() {
		case tensor.F16, tensor.BF16:
			ropeHalf(qc, out, pr, seq, width, heads, inv, 1, gain, nil, ropeFreqKey{}, backward)
		case tensor.F32:
			ropeApplyProfile(qc.Storage().F32(), out.Storage().F32(), seq, width, heads, pr.PosOffset, inv, gain, backward)
		case tensor.F64:
			ropeApplyProfile(qc.Storage().F64(), out.Storage().F64(), seq, width, heads, pr.PosOffset, inv, gain, backward)
		default:
			return fmt.Errorf("cpu: rope unsupported dtype %v", q.Dtype())
		}
		return nil
	}
	inv, posDiv, fk := cachedRoPEFreqs(2*half, pr)
	var zeta []float64
	if pr.XPos {
		zeta = backend.XPosScales(2*half, pr)
	}
	qc := q.Contiguous()
	switch q.Dtype() {
	case tensor.F16, tensor.BF16:
		ropeHalf(qc, out, pr, seq, width, heads, inv, posDiv, 1, zeta, fk, backward)
	case tensor.F32:
		ropeApply(qc.Storage().F32(), out.Storage().F32(), seq, width, heads, half,
			pr.PosOffset, posDiv, inv, zeta, fk, pr.XPosDownscale, backward)
	case tensor.F64:
		ropeApply(qc.Storage().F64(), out.Storage().F64(), seq, width, heads, half,
			pr.PosOffset, posDiv, inv, zeta, fk, pr.XPosDownscale, backward)
	default:
		return fmt.Errorf("cpu: rope unsupported dtype %v", q.Dtype())
	}
	return nil
}

// ropeApplyProfile rotates only the prefix selected by the profile. It also
// supports aliased input and output, used by quantized decode.
func ropeApplyProfile[T normFloat](x, out []T, seq, width, heads, posOff int, inv []float64, gain float64, backward bool) {
	hd, half := width/heads, len(inv)
	parallelWork(seq, width*8, func(lo, hi int) {
		cs, sn := make([]float64, half), make([]float64, half)
		for p := lo; p < hi; p++ {
			pos := float64(posOff + p)
			if backward {
				pos = -pos
			}
			for i, freq := range inv {
				s, c := math.Sincos(pos * freq)
				cs[i], sn[i] = gain*c, gain*s
			}
			for h := range heads {
				off := p*width + h*hd
				in, dst := x[off:off+hd], out[off:off+hd]
				for i, c := range cs {
					re, im := float64(in[i]), float64(in[i+half])
					s := sn[i]
					dst[i], dst[i+half] = T(re*c-im*s), T(im*c+re*s)
				}
				copy(dst[2*half:], in[2*half:])
			}
		}
	})
}

// ropeApply rotates every head's (i, i+half) pair of row p by angle
// ((PosOffset+p)/posDiv)·inv[i]. cos/sin (and the xPos ζ^±n pow) are computed
// once per (row, pair) and reused across heads; rows are parallel via the
// §T511 pool. Forward: (lo,hi) = (x·c−y·s, y·c+x·s), then ×ζ^e. Backward:
// scale first, then (lo,hi) = (x·c+y·s, −x·s+y·c) — exactly ref's order.
func ropeApply[T normFloat](x, out []T, seq, width, heads, half, posOff int,
	posDiv float64, inv, zeta []float64, fk ropeFreqKey, downscale, backward bool) {
	hd := 2 * half
	apply := func(plo, phi int) {
		var sc []float64
		if zeta != nil {
			sc = make([]float64, half)
		}
		for p := plo; p < phi; p++ {
			np := posOff + p
			n := float64(np)
			// per-position cos/sin row, memoized across calls (bit-exact); read-only
			//perfscan:ignore PS3079 RoPE rotate; trig hoisted per-row already, typed
			cs, sn := cachedRoPETrig(fk, np, n/posDiv, inv)
			if zeta != nil {
				e := n
				if downscale {
					e = -n
				}
				for i, z := range zeta {
					sc[i] = math.Pow(z, e)
				}
			}
			row := x[p*width : (p+1)*width]
			orow := out[p*width : (p+1)*width]
			for h := 0; h < heads; h++ {
				xlo := row[h*hd : h*hd+half : h*hd+half]
				xhi := row[h*hd+half : h*hd+hd : h*hd+hd]
				olo := orow[h*hd : h*hd+half : h*hd+half]
				ohi := orow[h*hd+half : h*hd+hd : h*hd+hd]
				if backward {
					for i := range half {
						gi, gih := float64(xlo[i]), float64(xhi[i])
						if sc != nil {
							gi *= sc[i]
							gih *= sc[i]
						}
						c, s := cs[i], sn[i]
						olo[i] = T(gi*c + gih*s)
						ohi[i] = T(-gi*s + gih*c)
					}
				} else {
					for i := range half {
						qi, qih := float64(xlo[i]), float64(xhi[i])
						c, s := cs[i], sn[i]
						lo, hi := qi*c-qih*s, qih*c+qi*s
						if sc != nil {
							lo *= sc[i]
							hi *= sc[i]
						}
						olo[i] = T(lo)
						ohi[i] = T(hi)
					}
				}
			}
		}
	}
	// At the measured Apple Silicon worker count, warming the pool costs
	// more than rotating these short F32 prompt rows on the caller's core.
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" && f32NativeKernels && !backward && zeta == nil &&
		seq >= 4 && seq < 16 && width <= (1<<15)/seq && runtime.GOMAXPROCS(0) == 8 {
		if _, ok := any(x).([]float32); ok {
			apply(0, seq)
			return
		}
	}
	parallelWork(seq, width*8, apply)
}

// decayTable precomputes γ^d with the SAME math.Pow calls ref makes per pair.
func decayTable(gamma float64, l int) []float64 {
	t := make([]float64, l)
	for d := range l {
		t[d] = math.Pow(gamma, float64(d))
	}
	return t
}

func retentionKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: retention wants (Q,K,V), got %d inputs", len(in))
	}
	q, k, v := in[0], in[1], in[2]
	for _, t := range in {
		if t.Ndim() != 2 {
			return nil, fmt.Errorf("cpu: retention needs rank-2 Q,K,V, got %dD", t.Ndim())
		}
	}
	l, dk := q.Shape()[0], q.Shape()[1]
	dv := v.Shape()[1]
	if k.Shape()[0] != l || v.Shape()[0] != l || k.Shape()[1] != dk {
		return nil, fmt.Errorf("cpu: retention needs Q,K [L,dk] and V [L,dv], got Q%v K%v V%v", q.Shape(), k.Shape(), v.Shape())
	}
	pa, _ := attrs.(backend.RetentionAttrs)
	g := pa.Gamma
	if g < 0 || g > 1 {
		return nil, fmt.Errorf("cpu: retention gamma %g out of [0,1]", g)
	}
	out := tensor.NewOn(ctx.Device(), q.Dtype(), tensor.Shape{l, dv})
	qc, kc, vc := q.Contiguous(), k.Contiguous(), v.Contiguous()
	if retentionScanEligible(l, dk, dv, g, qc, kc, vc) {
		retentionScanForward(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), out.Storage().F32(), l, dk, dv, g)
		return []*tensor.Tensor{out}, nil
	}
	decay := decayTable(g, l)
	switch q.Dtype() {
	case tensor.F32:
		retentionFwd(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), out.Storage().F32(), l, dk, dv, decay)
	case tensor.F64:
		retentionFwd(qc.Storage().F64(), kc.Storage().F64(), vc.Storage().F64(), out.Storage().F64(), l, dk, dv, decay)
	default:
		return nil, fmt.Errorf("cpu: retention unsupported dtype %v", q.Dtype())
	}
	return []*tensor.Tensor{out}, nil
}

// retentionFwd is the parallel form (QKᵀ⊙decay)V over concrete []T slices
// (T = float32|float64), accumulating in f64 for stability and ref-parity.
func retentionFwd[T normFloat](qs, ks, vs, os []T, l, dk, dv int, decay []float64) {
	parallelWork(l, l*(dk+dv)/2, func(lo, hi int) {
		//perfscan:ignore PS6008 retention per-task scratch alloc, reused
		p := make([]float64, l)
		//perfscan:ignore PS6008 retention per-task scratch alloc, reused
		acc := make([]float64, dv)
		for n := lo; n < hi; n++ {
			qn := qs[n*dk : n*dk+dk : n*dk+dk]
			// Unroll-and-jam the QKᵀ score dot over the free key index m: 4
			// independent accumulators for p[m..m+3] share each qn[i] load,
			// breaking the single-accumulator FMA latency chain. Each p[m] still
			// sums i ascending over identical operands → bit-identical (§V9).
			m := 0
			//perfscan:ignore PS3076 retention P.V already 2-way unroll-jammed
			for ; m+3 <= n; m += 4 {
				km0 := ks[m*dk : m*dk+dk : m*dk+dk]
				km1 := ks[(m+1)*dk : (m+1)*dk+dk : (m+1)*dk+dk]
				km2 := ks[(m+2)*dk : (m+2)*dk+dk : (m+2)*dk+dk]
				km3 := ks[(m+3)*dk : (m+3)*dk+dk : (m+3)*dk+dk]
				var a0, a1, a2, a3 float64
				//perfscan:ignore PS3010 retention V inner loop already jammed, ref order
				for i, qv := range qn {
					f := float64(qv)
					a0 += f * float64(km0[i])
					a1 += f * float64(km1[i])
					a2 += f * float64(km2[i])
					a3 += f * float64(km3[i])
				}
				p[m] = a0 * decay[n-m]
				p[m+1] = a1 * decay[n-m-1]
				p[m+2] = a2 * decay[n-m-2]
				p[m+3] = a3 * decay[n-m-3]
			}
			for ; m <= n; m++ {
				km := ks[m*dk : m*dk+dk : m*dk+dk]
				var a float64
				//perfscan:ignore PS3010 contiguous output copy, negligible
				for i, qv := range qn {
					a += float64(qv) * float64(km[i])
				}
				p[m] = a * decay[n-m]
			}
			// Key-outer/j-inner over an acc row: V is read along its contiguous
			// rows (was stride dv); each acc[j] still sums m ascending → identical
			// values (§V9 parity intact).
			for j := range acc {
				acc[j] = 0
			}
			// 2-way unroll-and-jam over the key index m: acc[j] takes its m then m+1
			// term as two separate roundings in ascending-m order, so the value is
			// bit-identical (§V9) while two independent V-load streams and one fewer
			// acc[] read-modify-write per key break the serial FADD-latency chain. This
			// mirrors the shipped FlashAttn/MHA P·V jams; the score dot above is already
			// 4-wide.
			mm := 0
			//perfscan:ignore PS3051 shape-validation error path, cold
			for ; mm+2 <= n+1; mm += 2 {
				p0, p1 := p[mm], p[mm+1]
				vr0 := vs[mm*dv : mm*dv+dv : mm*dv+dv]
				vr1 := vs[(mm+1)*dv : (mm+1)*dv+dv : (mm+1)*dv+dv]
				for j, vv0 := range vr0 {
					acc[j] = (acc[j] + p0*float64(vv0)) + p1*float64(vr1[j])
				}
			}
			for ; mm <= n; mm++ {
				pm := p[mm]
				vr := vs[mm*dv : mm*dv+dv : mm*dv+dv]
				for j, vv := range vr {
					//perfscan:ignore PS3017 dtype dispatch switch, one-time per call
					acc[j] += pm * float64(vv)
				}
			}
			or := os[n*dv : n*dv+dv : n*dv+dv]
			for j := range or {
				or[j] = T(acc[j])
			}
		}
	})
}

func retentionBackwardKernelCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 4 {
		return nil, fmt.Errorf("cpu: retention-backward wants (Q,K,V,dO), got %d inputs", len(in))
	}
	q, k, v, g := in[0], in[1], in[2], in[3]
	for _, t := range in {
		if t.Ndim() != 2 {
			return nil, fmt.Errorf("cpu: retention-backward needs rank-2 tensors")
		}
	}
	l, kd := q.Shape()[0], q.Shape()[1]
	vd := v.Shape()[1]
	if k.Shape()[0] != l || v.Shape()[0] != l || g.Shape()[0] != l || k.Shape()[1] != kd || g.Shape()[1] != vd {
		return nil, fmt.Errorf("cpu: retention-backward needs Q,K [L,dk], V,dO [L,dv]; got Q%v K%v V%v dO%v", q.Shape(), k.Shape(), v.Shape(), g.Shape())
	}
	pa, _ := attrs.(backend.RetentionAttrs)
	dq := tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())
	dK := tensor.NewOn(ctx.Device(), k.Dtype(), k.Shape())
	dV := tensor.NewOn(ctx.Device(), v.Dtype(), v.Shape())
	qc, kc, vc, gc := q.Contiguous(), k.Contiguous(), v.Contiguous(), g.Contiguous()
	if retentionScanEligible(l, kd, vd, pa.Gamma, qc, kc, vc, gc) {
		retentionScanBackward(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), gc.Storage().F32(),
			dq.Storage().F32(), dK.Storage().F32(), dV.Storage().F32(), l, kd, vd, pa.Gamma)
		return []*tensor.Tensor{dq, dK, dV}, nil
	}
	decay := decayTable(pa.Gamma, l)
	switch q.Dtype() {
	case tensor.F32:
		retentionBwd(qc.Storage().F32(), kc.Storage().F32(), vc.Storage().F32(), gc.Storage().F32(),
			dq.Storage().F32(), dK.Storage().F32(), dV.Storage().F32(), l, kd, vd, decay)
	case tensor.F64:
		retentionBwd(qc.Storage().F64(), kc.Storage().F64(), vc.Storage().F64(), gc.Storage().F64(),
			dq.Storage().F64(), dK.Storage().F64(), dV.Storage().F64(), l, kd, vd, decay)
	default:
		return nil, fmt.Errorf("cpu: retention-backward unsupported dtype %v", q.Dtype())
	}
	return []*tensor.Tensor{dq, dK, dV}, nil
}

// retentionBwd is the parallel backward for (QKᵀ⊙decay)V over concrete []T slices
// (T = float32|float64), accumulating in f64 and preserving each pass's exact
// operation order for ref-parity (§V9/§V10). gs is dO.
func retentionBwd[T normFloat](qs, ks, vs, gs, dqs, dks, dvs []T, l, kd, vd int, decay []float64) {
	_, isF32 := any(qs).([]float32) // dot4 reassociation fits the f32 budget only (F64 keeps serial dots)
	// Pass A: dQ rows are independent over n (m ≤ n ascending — ref's order).
	parallelWork(l, l*(kd+vd), func(lo, hi int) {
		//perfscan:ignore PS6008 retentionBwd per-task scratch alloc, reused
		row := make([]float64, kd)
		for n := lo; n < hi; n++ {
			for i := range row {
				row[i] = 0
			}
			gn := gs[n*vd : n*vd+vd : n*vd+vd]
			m := 0
			if !isF32 {
				// FOUR VALUE ROWS PER PASS OVER THE UPSTREAM GRADIENT. Each dp is a vd-term
				// reduction into one accumulator, so this loop is bound by add latency; four give
				// four chains that interleave and load each gn element once. The f32 arm below
				// already reduces four at a time inside dot4T — this is its f64 twin, which had
				// been left serial and had no benchmark to notice.
				//
				// Bit-identical: each dp sums its own terms in ascending j into its own
				// accumulator, and the decay and the row update are applied in ascending m.
				//perfscan:ignore PS3051,PS3076 Bwd PassB loop; already dot4T/f64-optimized | already dot4T-unrolled for F32, serial F64 oracle
				for ; m+3 <= n; m += 4 {
					v0 := vs[(m+0)*vd : (m+0)*vd+vd : (m+0)*vd+vd]
					v1 := vs[(m+1)*vd : (m+1)*vd+vd : (m+1)*vd+vd]
					v2 := vs[(m+2)*vd : (m+2)*vd+vd : (m+2)*vd+vd]
					v3 := vs[(m+3)*vd : (m+3)*vd+vd : (m+3)*vd+vd]
					var d0, d1, d2, d3 float64
					//perfscan:ignore PS3010 combine loop already single-pass fuses dp+rowV
					for j, gv := range gn {
						g := float64(gv)
						d0 += g * float64(v0[j])
						d1 += g * float64(v1[j])
						d2 += g * float64(v2[j])
						d3 += g * float64(v3[j])
					}
					//perfscan:ignore PS1007,PS3049 contiguous dK writeback, not strided (false positive) | contiguous dK row copy, negligible
					for o, dp := range [4]float64{d0, d1, d2, d3} {
						dA := dp * decay[n-m-o]
						km := ks[(m+o)*kd : (m+o)*kd+kd : (m+o)*kd+kd]
						for i, kv := range km {
							//perfscan:ignore PS3017 contiguous dV row copy, negligible
							row[i] += dA * float64(kv)
						}
					}
				}
			}
			for ; m <= n; m++ {
				vm := vs[m*vd : m*vd+vd : m*vd+vd]
				var dp float64
				if isF32 {
					dp = dot4T(gn, vm)
				} else {
					//perfscan:ignore PS3010 stale line; inner loop already jammed, ref order
					for j, gv := range gn {
						dp += float64(gv) * float64(vm[j])
					}
				}
				dA := dp * decay[n-m]
				km := ks[m*kd : m*kd+kd : m*kd+kd]
				for i, kv := range km {
					//perfscan:ignore PS3017 stale line; dtype dispatch/setup, one-time
					row[i] += dA * float64(kv)
				}
			}
			or := dqs[n*kd : n*kd+kd : n*kd+kd]
			for i := range or {
				or[i] = T(row[i])
			}
		}
	})
	// Pass B: dK/dV rows are independent over m (n ≥ m ascending — ref's order).
	parallelWork(l, l*(kd+vd), func(lo, hi int) {
		//perfscan:ignore PS6008 stale (beyond EOF); per-task scratch alloc
		rowK := make([]float64, kd)
		//perfscan:ignore PS6008 stale (beyond EOF); per-task scratch alloc
		rowV := make([]float64, vd)
		for m := lo; m < hi; m++ {
			for i := range rowK {
				rowK[i] = 0
			}
			for j := range rowV {
				rowV[j] = 0
			}
			km := ks[m*kd : m*kd+kd : m*kd+kd]
			vm := vs[m*vd : m*vd+vd : m*vd+vd]
			n := m
			if !isF32 {
				// Four query rows per pass over the key row, the f64 twin of the dot4T the f32 arm
				// uses below. Only the SCORE is grouped: the rest of each iteration reads its own
				// gradient row and updates the running rowV and rowK, and stays per-n in ascending
				// order, so nothing else moves.
				//perfscan:ignore PS3076 stale (beyond EOF); already-unrolled kernel loop
				for ; n+3 < l; n += 4 {
					q0 := qs[(n+0)*kd : (n+0)*kd+kd : (n+0)*kd+kd]
					q1 := qs[(n+1)*kd : (n+1)*kd+kd : (n+1)*kd+kd]
					q2 := qs[(n+2)*kd : (n+2)*kd+kd : (n+2)*kd+kd]
					q3 := qs[(n+3)*kd : (n+3)*kd+kd : (n+3)*kd+kd]
					var a0, a1, a2, a3 float64
					//perfscan:ignore PS3010 stale (beyond EOF); inner MAC already jammed
					for i, kv := range km {
						f := float64(kv)
						a0 += float64(q0[i]) * f
						a1 += float64(q1[i]) * f
						a2 += float64(q2[i]) * f
						a3 += float64(q3[i]) * f
					}
					//perfscan:ignore PS1007,PS3049,PS3053 stale (beyond EOF); contiguous writeback, not strided | stale (beyond EOF); contiguous row copy | stale (beyon
					for o, a := range [4]float64{a0, a1, a2, a3} {
						qn := qs[(n+o)*kd : (n+o)*kd+kd : (n+o)*kd+kd]
						pnm := a * decay[n+o-m]
						gn := gs[(n+o)*vd : (n+o)*vd+vd : (n+o)*vd+vd]
						var dp float64
						for j, gv := range gn {
							gnj := float64(gv)
							dp += gnj * float64(vm[j])
							rowV[j] += pnm * gnj
						}
						dA := dp * decay[n+o-m]
						for i, qv := range qn {
							//perfscan:ignore PS3017 stale (beyond EOF); dispatch/setup one-time
							rowK[i] += dA * float64(qv)
						}
					}
				}
			}
			for ; n < l; n++ {
				qn := qs[n*kd : n*kd+kd : n*kd+kd]
				var a float64
				if isF32 {
					a = dot4T(qn, km)
				} else {
					//perfscan:ignore PS3010 stale (beyond EOF); inner MAC already jammed
					for i, qv := range qn {
						a += float64(qv) * float64(km[i])
					}
				}
				pnm := a * decay[n-m]
				gn := gs[n*vd : n*vd+vd : n*vd+vd]
				var dp float64
				for j, gv := range gn {
					gnj := float64(gv)
					dp += gnj * float64(vm[j])
					rowV[j] += pnm * gnj
				}
				dA := dp * decay[n-m]
				for i, qv := range qn {
					//perfscan:ignore PS3017 stale (beyond EOF); dispatch/setup one-time
					rowK[i] += dA * float64(qv)
				}
			}
			ok := dks[m*kd : m*kd+kd : m*kd+kd]
			for i := range ok {
				ok[i] = T(rowK[i])
			}
			ov := dvs[m*vd : m*vd+vd : m*vd+vd]
			for j := range ov {
				ov[j] = T(rowV[j])
			}
		}
	})
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpFlashAttn, dt, flashAttnKernelCPU)
		std.add(backend.OpRetention, dt, retentionKernelCPU)
		std.add(backend.OpRetentionBackward, dt, retentionBackwardKernelCPU)
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		std.add(backend.OpRoPE, dt, ropeKernelCPU)
		std.add(backend.OpRoPEBackward, dt, ropeBackwardKernelCPU)
	}
}
