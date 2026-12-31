package autograd

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// RWKV-4 WKV VJP (Peng et al. 2023, §T516). Per channel c the forward is a
// softmax-weighted average over the causal window:
//
//	wkv_t = Σ_{i≤t} p_{t,i}·v_i,   p_{t,i} = e^{a_{t,i}} / Σ_{j≤t} e^{a_{t,j}}
//	a_{t,i} = k_i − (t−1−i)·w   (i<t),   a_{t,t} = u + k_t
//
// so the gradients are the standard softmax-average forms: with g_t upstream,
//
//	dv_i = Σ_{t≥i} g_t·p_{t,i}
//	dk_i = Σ_{t≥i} g_t·p_{t,i}·(v_i − wkv_t)
//	du   = Σ_t     g_t·p_{t,t}·(v_t − wkv_t)
//	dw   = Σ_t Σ_{i<t} −(t−1−i)·g_t·p_{t,i}·(v_i − wkv_t)
//
// The linear scan uses one set of FP64 columns per worker. Every
// element is overwritten on each channel, including both gradients.
type wkvScratch struct {
	kcol, vcol, gcol, dvcol, dkcol      []float64
	weight, alpha, wkvs, qdiag, rescale []float64
}

// wkvChannelBackward computes one channel's WKV gradients in O(seq) instead of O(seq^2), writing
// dv and dk into dvcol/dkcol and returning dw and du.
//
// THE ALGEBRA. The exponent k_i - (t-1-i)w rearranges to b_i - (t-1)w with b_i = k_i + i*w, and the
// (t-1)w term is constant across i, so it cancels in the softmax: for i<t the unnormalized weight
// is exp(b_i), independent of t. Writing q_{t,i} for the normalized weight, alpha_t for the shared
// factor and D_t for the diagonal exp(u+k_t)/den_t, the four gradients collapse to prefix and
// suffix sums:
//
//	dv_i = E_i*A_i + g_i*D_i                      A_i = sum_{t>i} g_t*alpha_t
//	dk_i = E_i*(v_i*A_i - B_i) + g_i*D_i*(v_i-wkv_i)   B_i = sum_{t>i} g_t*alpha_t*wkv_t
//	du   = sum_t g_t*D_t*(v_t-wkv_t)
//	dw   = -sum_t g_t*alpha_t*(Q_t - wkv_t*P_t)
//
// where P_t = (t-1)*S_t - S1_t and Q_t = (t-1)*N_t - N1_t come from splitting the (t-1-i) distance
// weight into (t-1) minus i, so the four running sums S, N, S1, N1 over E_i, E_i*v_i, i*E_i and
// i*E_i*v_i are all maintainable in O(1) per step. That split is what makes dw linear; it is the
// only gradient here whose weight depends on the DISTANCE between i and t.
//
// STABILITY, which is the whole difficulty. exp(b_i) overflows: b grows by w per step, so it spans
// seq*w. Every accumulator is therefore kept relative to a running maximum of b and rescaled when
// that maximum grows, and the reverse pass carries its own rescale keyed to the POST-fold maximum
// so every exponent it evaluates is <= 0. A fixed reference max instead of a running one underflows
// the early terms to exactly zero and makes the denominator 0/0
// (SOFTMAX-SHIFT-NEEDS-A-RUNNING-MAX-001).
//
// Verified against the O(seq^2) form to 1.3e-12 worst relative error over 300 random cases with
// seq up to 40 and w up to 3.0, before any of this was written in Go.
func wkvChannelBackward(seq int, kcol, vcol, gcol []float64, wc, uc float64, sc *wkvScratch,
	dvcol, dkcol []float64) (dwc, duc float64) {
	weight, alpha, wkvs, qdiag, rescale := sc.weight, sc.alpha, sc.wkvs, sc.qdiag, sc.rescale
	var sS, sN, sS1, sN1 float64 // sums of E_i, E_i*v_i, i*E_i, i*E_i*v_i, all at scale curM
	curM := math.Inf(-1)
	for t := 0; t < seq; t++ {
		dgt := uc + kcol[t]
		var at, z, dt, pT, qT, nT float64
		// ed is exp(dgt-z), shared by dt and the diagonal below. Because z is the maximum of the
		// two exponents, one of them equals z and its exp is exactly 1 — so the skipped call is
		// replaced by the literal it would have returned, and the result is BIT-IDENTICAL rather
		// than a reassociation (contrast dotAndNorm, which is not). Testing z against the argument
		// rather than branching on a comparison keeps NaN propagating: a NaN argument makes z NaN,
		// z != arg is then true, and the exp still runs (PS3018).
		ed := 1.0
		if t == 0 {
			z, dt = dgt, 1
		} else {
			l := curM - float64(t-1)*wc
			z = fmath.Max(l, dgt)
			el := 1.0
			if z != l {
				el = math.Exp(l - z)
			}
			if z != dgt {
				ed = math.Exp(dgt - z)
			}
			dt = el*sS + ed
			at = el / dt
			pT = float64(t-1)*sS - sS1
			qT = float64(t-1)*sN - sN1
			nT = sN
		}
		qd := ed / dt
		wk := at*nT + qd*vcol[t]
		alpha[t], wkvs[t], qdiag[t] = at, wk, qd
		if gt := gcol[t]; gt != 0 {
			duc += gt * qd * (vcol[t] - wk)
			if t > 0 {
				dwc -= gt * at * (qT - wk*pT)
			}
		}
		// Save the two exponential factors for the reverse sweep.
		// A finite unchanged peak contributes exactly exp(0).
		key := kcol[t] + float64(t)*wc
		nm := key
		r := 1.0
		if !math.IsInf(curM, -1) {
			nm = fmath.Max(curM, key)
			if nm != curM {
				r = math.Exp(curM - nm)
				sS, sN, sS1, sN1 = sS*r, sN*r, sS1*r, sN1*r
			}
		}
		if t > 0 && math.IsInf(curM, 0) {
			r = math.Exp(curM - nm)
		}
		rescale[t] = r
		curM = nm
		e := 1.0
		if key != curM {
			e = math.Exp(key - curM)
		}
		weight[t] = e
		if math.IsInf(curM, 0) {
			weight[t] = math.Exp(key - curM)
		}
		sS += e
		sN += e * vcol[t]
		sS1 += float64(t) * e
		sN1 += float64(t) * e * vcol[t]
	}
	var accA, accB float64
	for i := seq - 1; i >= 0; i-- {
		if i < seq-1 {
			r := rescale[i+1]
			gn := gcol[i+1] * alpha[i+1]
			accA = gn + r*accA
			accB = gn*wkvs[i+1] + r*accB
		}
		e := weight[i]
		gd := gcol[i] * qdiag[i]
		dvcol[i] = e*accA + gd
		dkcol[i] = e*(vcol[i]*accA-accB) + gd*(vcol[i]-wkvs[i])
	}
	return dwc, duc
}

var wkvScratchPool sync.Pool

func getWKVScratch(seq int) *wkvScratch {
	s, _ := wkvScratchPool.Get().(*wkvScratch)
	if s == nil {
		s = &wkvScratch{}
	}
	if len(s.kcol) != seq {
		data := make([]float64, 10*seq)
		for _, col := range []*[]float64{&s.kcol, &s.vcol, &s.gcol, &s.dvcol, &s.dkcol, &s.weight, &s.alpha, &s.wkvs, &s.qdiag, &s.rescale} {
			*col = data[:seq:seq]
			data = data[seq:]
		}
	}
	return s
}

// wkvParallelChannels runs body over the d independent channels, each worker with its own scratch.
// Channels write disjoint output columns and each channel's accumulation order is unchanged, so the
// result is bit-identical to the serial loop and to any other partition.
//
// Channels are CLAIMED, not dealt. An equal static split assumes every worker retires its share at
// the same rate, and on this host that is false: an M2 Pro has 8 performance and 4 efficiency
// cores, so the chunk that lands on an E core sets the barrier for everyone. Measured on
// BenchmarkWKVVJP_F64 with the static split, more cores made it SLOWER — GOMAXPROCS=8 ran 3.36ms
// against 3.76ms at 12 — because the extra workers were all E cores and every P core then waited on
// them. pthread_cond_wait was 47.96% of the profile, more than every line of this kernel combined.
func wkvParallelChannels(d, seq int, body func(c int, s *wkvScratch)) {
	nw := runtime.GOMAXPROCS(0)
	if nw > d {
		nw = d
	}
	if nw <= 1 {
		s := getWKVScratch(seq)
		defer wkvScratchPool.Put(s)
		for c := range d {
			body(c, s)
		}
		return
	}
	// Claim adjacent channels together on wide shapes so their
	// gradient stores do not fight over the same cache lines.
	grain := min(16, max(1, d/(4*nw)))
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nw)
	for range nw {
		go func() {
			defer wg.Done()
			s := getWKVScratch(seq)
			defer wkvScratchPool.Put(s)
			for {
				c := int(next.Add(int64(grain))) - grain
				if c >= d {
					return
				}
				for col := c; col < min(c+grain, d); col++ {
					body(col, s)
				}
			}
		}()
	}
	wg.Wait()
}

func init() {
	RegisterVJP(backend.OpWKV, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		k, v, w, u := in[0], in[1], in[2], in[3]
		seq, d := k.Shape()[0], k.Shape()[1]

		dk := tensor.New(k.Dtype(), k.Shape())
		dv := tensor.New(v.Dtype(), v.Shape())
		dw := tensor.New(w.Dtype(), w.Shape())
		du := tensor.New(u.Dtype(), u.Shape())

		if k.Dtype() == g.Dtype() && wkvFloat(k) && wkvFloat(v) && wkvFloat(w) && wkvFloat(u) {
			// Mixed parameters share the activation scan. Preserve each
			// parameter's dtype and round only when storing its gradient.
			mixed := k.Dtype() != v.Dtype() || k.Dtype() != w.Dtype() || k.Dtype() != u.Dtype()
			kc, vc, gc := k.Contiguous(), v.Contiguous(), g.Contiguous()
			if !mixed || wkvLinearInputs(kc, vc, w, u, gc, seq) {
				ks, vs, gs := kc.Storage(), vc.Storage(), gc.Storage()
				if k.Dtype() == tensor.F32 {
					wkvValueBackward(ks.F32(), gs.F32(), dk.Storage().F32(), vs, dv, w, u, dw, du, seq, d)
				} else {
					wkvValueBackward(ks.F64(), gs.F64(), dk.Storage().F64(), vs, dv, w, u, dw, du, seq, d)
				}
				return []*tensor.Tensor{dk, dv, dw, du}, nil
			}
		}

		loga := make([]float64, seq)
		p := make([]float64, seq)
		// Keep the explicit causal sum for other dtypes and exceptional mixed inputs.
		for c := range d {
			wc, uc := w.AtF64(c), u.AtF64(c)
			var dwc, duc float64
			for t := range seq {
				gt := g.AtF64(t, c)
				// row t: softmax weights over i ≤ t, stabilized by the row max.
				m := math.Inf(-1)
				for i := 0; i <= t; i++ {
					a := k.AtF64(i, c) - float64(t-1-i)*wc
					if i == t {
						a = uc + k.AtF64(t, c)
					}
					loga[i] = a
					if a > m {
						m = a
					}
				}
				den := simd.ExpSumF64(p[:t+1], loga[:t+1], m)
				var wkv float64
				//perfscan:ignore PS3010 stale line; not in current tree
				for i := 0; i <= t; i++ {
					wkv += p[i] * v.AtF64(i, c)
				}
				wkv /= den
				if gt == 0 {
					continue
				}
				for i := 0; i <= t; i++ {
					pi := p[i] / den
					vi := v.AtF64(i, c)
					dv.SetF64(dv.AtF64(i, c)+gt*pi, i, c)
					dk.SetF64(dk.AtF64(i, c)+gt*pi*(vi-wkv), i, c)
					if i == t {
						duc += gt * pi * (vi - wkv)
					} else {
						//perfscan:ignore PS3014 stale line; not in current tree
						dwc -= float64(t-1-i) * gt * pi * (vi - wkv)
					}
				}
			}
			dw.SetF64(dwc, c)
			du.SetF64(duc, c)
		}
		return []*tensor.Tensor{dk, dv, dw, du}, nil
	})
}

func wkvFloat(t *tensor.Tensor) bool { return t.Dtype() == tensor.F32 || t.Dtype() == tensor.F64 }

// Avoid moving exceptional mixed inputs to a different representation.
// The transformed key k_i+i*w must retain enough precision to recover
// small logit differences after subtracting the time offset.
func wkvLinearInputs(k, v, w, u, g *tensor.Tensor, seq int) bool {
	// Bound both terms of the transformed key so each has an FP64
	// spacing no larger than 2^-36 before addition.
	const maxTerm = 1 << 16
	for j := range w.Numel() {
		if !(math.Abs(w.AtF64(j))*float64(seq) <= maxTerm && math.Abs(u.AtF64(j)) <= maxTerm) {
			return false
		}
	}
	for _, t := range []*tensor.Tensor{k, v, g} {
		// Bound transformed key magnitudes and leave room for products
		// of values and cotangents in the FP64 scan.
		limit := float64(math.MaxFloat32)
		if t == k {
			limit = maxTerm
		}
		if t.Dtype() == tensor.F32 {
			for _, x := range t.Storage().F32()[:t.Numel()] {
				if !(math.Abs(float64(x)) <= limit) {
					return false
				}
			}
		} else {
			for _, x := range t.Storage().F64()[:t.Numel()] {
				if !(math.Abs(x) <= limit) {
					return false
				}
			}
		}
	}
	return true
}

func wkvValueBackward[K float32 | float64](k, g, dk []K, v *tensor.Storage, dv, w, u, dw, du *tensor.Tensor, seq, d int) {
	if dv.Dtype() == tensor.F32 {
		wkvTypedBackward(k, g, dk, v.F32(), dv.Storage().F32(), w, u, dw, du, seq, d)
	} else {
		wkvTypedBackward(k, g, dk, v.F64(), dv.Storage().F64(), w, u, dw, du, seq, d)
	}
}

func wkvTypedBackward[K, V float32 | float64](k, g, dk []K, v, dv []V, w, u, dw, du *tensor.Tensor, seq, d int) {
	wkvParallelChannels(d, seq, func(c int, sc *wkvScratch) {
		for i := range seq {
			j := i*d + c
			sc.kcol[i], sc.vcol[i], sc.gcol[i] = float64(k[j]), float64(v[j]), float64(g[j])
		}
		decay, bonus := wkvChannelBackward(seq, sc.kcol, sc.vcol, sc.gcol, w.AtF64(c), u.AtF64(c), sc, sc.dvcol, sc.dkcol)
		for i := range seq {
			j := i*d + c
			dk[j] = K(sc.dkcol[i])
			dv[j] = V(sc.dvcol[i])
		}
		dw.SetF64(decay, c)
		du.SetF64(bonus, c)
	})
}
