package autograd

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/internal/routerloss"
	"github.com/jxsl13/goai/tensor"
)

// moeParallelTokens runs body over disjoint token ranges across the worker pool, handing
// each worker its own per-token scratch buffer. Tokens are independent in the
// MoE-combine backward (de[i][t,:] and dw[t,:] are per-token disjoint, no cross-token
// reduction), so parallelizing them is bit-exact. Small work / single core stays serial.
func moeParallelTokens(tks, work, scratchLen int, body func(tLo, tHi int, scratch []float64)) {
	nw := runtime.GOMAXPROCS(0)
	if nw > tks {
		nw = tks
	}
	if nw <= 1 || tks*work < 1<<14 {
		body(0, tks, make([]float64, scratchLen))
		return
	}
	// Tokens are CLAIMED, not dealt — see distillParallelRows for why a static split stalls on
	// this 8P+4E host. The scratch stays one per WORKER, allocated once outside the claim loop.
	const grain = 16 // tokens per claim
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(nw)
	for range nw {
		go func() {
			defer wg.Done()
			scratch := make([]float64, scratchLen)
			for {
				lo := int(next.Add(grain)) - grain
				if lo >= tks {
					return
				}
				body(lo, min(lo+grain, tks), scratch)
			}
		}()
	}
	wg.Wait()
}

// MoE load-balancing loss VJP (Fedus et al. 2021). With L = α·N·Σ_i F_i·P̄_i,
// F_i = f_i/T the DETACHED dispatch fraction and P̄_i = mean_t softmax(logits_t)_i,
// only P̄ is differentiable, so through the softmax Jacobian
//
//	∂L/∂logits_{t,j} = g·(α·N/T)·p_{t,j}·(F_j − Σ_i F_i·p_{t,i})
//
// The assignments (hard dispatch counts) are constant → nil gradient (§R61).
func init() {
	RegisterVJP(backend.OpRoutedCombine, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return hostmoe.CombineGrad(in, g)
	})
	RegisterVJP(backend.OpMoEBalance, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		a, _ := attrs.(backend.MoEBalanceAttrs)
		c := routerloss.Config{Balance: true, Alpha: a.WithDefaults().Alpha, Gradient: true, Seed: g.AtF64()}
		_, dx, err := c.Run(in[0], in[1])
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{dx, nil}, nil
	})

	// MoE combine VJP (Mixtral §R61). With ŵ_i = w_i/denom, denom = Σ_i w_i, and
	// out_d = Σ_i ŵ_i·e_{i,d}, the gradients into the (masked) gate weights and
	// each expert output are:
	//
	//	∂e_{i,d}      : g_d·ŵ_i
	//	∂w_{j}        : (1/denom)·Σ_d g_d·(e_{j,d} − out_d)      (through the renorm)
	//
	// Non-selected experts have w=0 upstream (masked), so their gate gradient is
	// zeroed by the OpMul-with-mask VJP — routing stays detached (§R61).
	RegisterVJP(backend.OpMoECombine, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		w := in[0]
		experts := in[1:]
		e := len(experts)
		tks, d := w.Shape()[0], experts[0].Shape()[1]

		dw := tensor.New(w.Dtype(), w.Shape())
		de := make([]*tensor.Tensor, e)
		for i := range e {
			de[i] = tensor.New(experts[i].Dtype(), experts[i].Shape())
		}

		// Contiguous typed views of the inputs; outputs (dw, de) are fresh & contiguous.
		wc, gc := w.Contiguous(), g.Contiguous()
		ec := make([]*tensor.Tensor, e)
		for i := range e {
			ec[i] = experts[i].Contiguous()
		}
		computed := false
		out := make([]float64, d) // renormalized mixture, per token

		switch w.Dtype() {
		case tensor.F64:
			ok := gc.Dtype() == tensor.F64
			for i := range e {
				if ec[i].Dtype() != tensor.F64 {
					ok = false
				}
			}
			if ok {
				ws, gs := wc.Storage().F64(), gc.Storage().F64()
				es, des := make([][]float64, e), make([][]float64, e)
				for i := range e {
					es[i], des[i] = ec[i].Storage().F64(), de[i].Storage().F64()
				}
				dws := dw.Storage().F64()
				moeParallelTokens(tks, d, d+e, func(tLo, tHi int, scratch []float64) {
					out, normalized := scratch[:d], scratch[d:]
					for t := tLo; t < tHi; t++ {
						wb, eb := t*e, t*d
						var denom float64
						//perfscan:ignore PS3010 denom reduction over top-k e (2-8), low trip count
						for i := range e {
							denom += ws[wb+i]
						}
						if denom <= 0 {
							continue // no selected expert → zero gradients this token
						}
						for i := range e {
							normalized[i] = ws[wb+i] / denom
						}
						j := 0
						// Four adjacent outputs keep independent registers while each expert
						// contributes in the original ascending order.
						//perfscan:ignore PS3067 tokens already parallel via moeParallelTokens
						for ; j+3 < d; j += 4 {
							var a0, a1, a2, a3 float64
							//perfscan:ignore PS1010 four-output tile amortizes expert-row loads and measured 1.113x over row-major F64
							for i := range e {
								wi, ei := normalized[i], es[i][eb+j:eb+j+4]
								a0 += wi * ei[0]
								a1 += wi * ei[1]
								a2 += wi * ei[2]
								a3 += wi * ei[3]
							}
							out[j], out[j+1], out[j+2], out[j+3] = a0, a1, a2, a3
						}
						for ; j < d; j++ {
							var acc float64
							for i := range e {
								//perfscan:ignore PS1010 scalar tail covers at most three outputs after the four-output tile
								acc += normalized[i] * es[i][eb+j]
							}
							out[j] = acc
						}
						for i := range e {
							wi := normalized[i]
							var dwSum float64
							for j := range d {
								gj := gs[eb+j]
								des[i][eb+j] = gj * wi               // ∂e_{i,d}
								dwSum += gj * (es[i][eb+j] - out[j]) // through renorm
							}
							dws[wb+i] = dwSum / denom
						}
					}
				})
				computed = true
			}
		case tensor.F32:
			ok := gc.Dtype() == tensor.F32
			for i := range e {
				if ec[i].Dtype() != tensor.F32 {
					ok = false
				}
			}
			if ok {
				ws, gs := wc.Storage().F32(), gc.Storage().F32()
				es, des := make([][]float32, e), make([][]float32, e)
				for i := range e {
					es[i], des[i] = ec[i].Storage().F32(), de[i].Storage().F32()
				}
				dws := dw.Storage().F32()
				moeParallelTokens(tks, d, d+e, func(tLo, tHi int, scratch []float64) {
					out, normalized := scratch[:d], scratch[d:]
					for t := tLo; t < tHi; t++ {
						wb, eb := t*e, t*d
						var denom float64
						//perfscan:ignore PS3010 denom reduction over top-k e (2-8), low trip count
						for i := range e {
							denom += float64(ws[wb+i])
						}
						if denom <= 0 {
							continue // no selected expert → zero gradients this token
						}
						for i := range e {
							normalized[i] = float64(ws[wb+i]) / denom
						}
						clear(out)
						// F32's widen-to-F64 conversion favors one contiguous pass per expert;
						// each output still receives experts in the original ascending order.
						//perfscan:ignore PS3067 tokens already parallel via moeParallelTokens
						for i := range e {
							wi, ei := normalized[i], es[i][eb:eb+d]
							for j := range d {
								//perfscan:ignore PS1007 row-major stream measured 1.035x over the four-output F32 widen path
								out[j] += wi * float64(ei[j])
							}
						}
						for i := range e {
							wi := normalized[i]
							var dwSum float64
							for j := range d {
								gj := float64(gs[eb+j])
								des[i][eb+j] = float32(gj * wi)               // ∂e_{i,d}
								dwSum += gj * (float64(es[i][eb+j]) - out[j]) // through renorm
							}
							dws[wb+i] = float32(dwSum / denom)
						}
					}
				})
				computed = true
			}
		}

		if !computed { // generic fallback (mixed / exotic dtype)
			for t := range tks {
				var denom float64
				for i := range e {
					denom += w.AtF64(t, i)
				}
				if denom <= 0 {
					continue // no selected expert → zero gradients this token
				}
				//perfscan:ignore PS3067 exotic-dtype fallback, cold path
				for j := range d {
					var acc float64
					//perfscan:ignore PS3010 exotic-dtype fallback acc, cold path
					for i := range e {
						acc += (w.AtF64(t, i) / denom) * experts[i].AtF64(t, j)
					}
					out[j] = acc
				}
				for i := range e {
					wi := w.AtF64(t, i) / denom
					var dwSum float64
					for j := range d {
						gj := g.AtF64(t, j)
						de[i].SetF64(gj*wi, t, j)                       // ∂e_{i,d}
						dwSum += gj * (experts[i].AtF64(t, j) - out[j]) // through renorm
					}
					dw.SetF64(dwSum/denom, t, i)
				}
			}
		}

		grads := make([]*tensor.Tensor, e+1)
		grads[0] = dw
		copy(grads[1:], de)
		return grads, nil
	})

	// z-loss VJP (§R113). L = Coeff·mean_i(lseᵢ²), lseᵢ = logsumexp(logits_i). With
	// d(lse)/d(logit_j) = softmax_j, ∂L/∂logits_{i,j} = g·Coeff·2·lseᵢ·softmax_{i,j}/B.
	RegisterVJP(backend.OpZLoss, func(_ *backend.Context, in, _ []*tensor.Tensor, attrs backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		a, _ := attrs.(backend.ZLossAttrs)
		c := routerloss.Config{Z: true, Coeff: a.Coeff, Gradient: true, Seed: g.AtF64()}
		_, dx, err := c.Run(in[0], nil)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{dx}, nil
	})
}
