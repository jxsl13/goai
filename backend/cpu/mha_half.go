package cpu

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/halfattn"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

type halfMHA struct{ bf bool }

func (op halfMHA) kernel(backward bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		a, err := halfattn.Validate(in, attrs, backward)
		if err != nil {
			return nil, err
		}
		q, k := in[0], in[1]
		sq, sk := q.Shape()[0]/a.Batch, k.Shape()[0]/a.Batch
		dm, dk := q.Shape()[1], q.Shape()[1]/a.Heads
		geo := mhaGeo{sq: sq, sk: sk, dm: dm, dk: dk, kvDM: k.Shape()[1], heads: a.Heads, rep: a.Heads / a.KVHeads, off: sk - sq, window: a.Window, causal: a.Causal, scale: a.Scale / math.Sqrt(float64(dk))}
		if a.ALiBi {
			geo.slopes = backend.ALiBiSlopes(a.Heads)
		}
		out := []*tensor.Tensor{tensor.NewOn(ctx.Device(), q.Dtype(), q.Shape())}
		if backward {
			out = append(out, tensor.NewOn(ctx.Device(), q.Dtype(), k.Shape()), tensor.NewOn(ctx.Device(), q.Dtype(), k.Shape()))
		}
		if sq == 0 {
			return out, nil
		}
		qs, ks, vs := halfInput(q), halfInput(k), halfInput(in[2])
		if backward {
			op.backward(qs, ks, vs, halfInput(in[3]), halfInput(out[0]), halfInput(out[1]), halfInput(out[2]), geo, a.Batch)
		} else {
			op.forward(qs, ks, vs, halfInput(out[0]), geo, a.Batch)
		}
		return out, nil
	}
}

func (op halfMHA) load(dst []float64, src []uint16) {
	var buf [256]float32
	for i := 0; i < len(dst); i += len(buf) {
		n := min(len(buf), len(dst)-i)
		if op.bf {
			half.WidenBF16Words(buf[:n], src[i:][:n])
		} else {
			half.WidenF16Words(buf[:n], src[i:][:n])
		}
		for j, v := range buf[:n] {
			dst[i+j] = float64(v)
		}
	}
}

func (op halfMHA) store(dst []uint16, src []float64) {
	var buf [256]float32
	for i := 0; i < len(src); i += len(buf) {
		n := min(len(buf), len(src)-i)
		for j, v := range src[i:][:n] {
			buf[j] = float32(v)
		}
		if op.bf {
			half.NarrowBF16Words(dst[i:][:n], buf[:n])
		} else {
			half.NarrowF16Words(dst[i:][:n], buf[:n])
		}
	}
}

// The optimized forward kernels split query rows across workers, so even
// multi-query attention can use all cores. Reuse scratch across batches.
func (op halfMHA) forward(q, k, v, y []uint16, g mhaGeo, batch int) {
	nq, nk := g.sq*g.dm, g.sk*g.kvDM
	work := getF64Raw(nq + 2*nk)
	defer putF64(work)
	buf := *work
	qw, kw, vw := buf[:nq], buf[nq:nq+nk], buf[nq+nk:]
	// Each forward kernel consumes a query row (or tile) completely
	// before writing the corresponding output. K and V stay disjoint.
	out := qw
	for b := range batch {
		op.load(qw, q[b*nq:])
		op.load(kw, k[b*nk:])
		op.load(vw, v[b*nk:])
		if (halfMHAForward == nil || !halfMHAForward(qw, kw, vw, out, g)) && !mhaForwardVector(qw, kw, vw, out, g, mhaF64Vector, mhaBoundedF64Inputs, simd.ExpSumF64Exact) {
			mhaFwd(qw, kw, vw, out, g)
		}
		op.store(y[b*nq:], out)
	}
}

// Set only on hosts with the ordered matrix tile implementation.
var halfMHAForward func(q, k, v, out []float64, g mhaGeo) bool
var halfMHAHead func(q, k, v, up, dq, dk, dv []float64, g mhaGeo, add bool) bool

// Each worker owns a complete KV group. Keep shared gradients in FP64
// across query heads and write each output word once.
func (op halfMHA) backward(q, k, v, up, dq, dk, dv []uint16, g mhaGeo, batch int) {
	seq, width := g.sq, g.dk
	span := seq * width
	groups := g.heads / g.rep
	parallelWork(batch*groups, g.rep*seq*span, func(lo, hi int) {
		work := getF64Raw(7*span + 2*seq + width)
		defer putF64(work)
		buf := *work
		panel := func(i int) []float64 { return buf[i*span:][:span] }
		qw, kw, vw, uw := panel(0), panel(1), panel(2), panel(3)
		dqw, dkw, dvw := panel(4), panel(5), panel(6)
		tail := buf[7*span:]
		scratch := mhaBwdScratch{a: tail[:seq], dA: tail[seq : 2*seq], dqRow: tail[2*seq:]}
		one := g
		one.heads, one.rep, one.dm, one.kvDM = 1, 1, width, width
		for task := lo; task < hi; task++ {
			batchIndex, kv := task/groups, task%groups
			kvBase := batchIndex*seq*g.kvDM + kv*width
			for i := range seq {
				off := kvBase + i*g.kvDM
				op.load(kw[i*width:][:width], k[off:])
				op.load(vw[i*width:][:width], v[off:])
			}
			clear(dkw)
			clear(dvw)
			for r := range g.rep {
				h := kv*g.rep + r
				if g.slopes != nil {
					one.slopes = g.slopes[h : h+1]
				}
				base := batchIndex*seq*g.dm + h*width
				for i := range seq {
					off := base + i*g.dm
					op.load(qw[i*width:][:width], q[off:])
					op.load(uw[i*width:][:width], up[off:])
				}
				if halfMHAHead == nil || !halfMHAHead(qw, kw, vw, uw, dqw, dkw, dvw, one, r != 0) {
					kernels := mhaSelectBackwardKernels(qw, kw, vw, uw, one)
					mhaBwdHead(qw, kw, vw, uw, dqw, dkw, dvw, &scratch, one, 0, false, kernels)
				}
				for i := range seq {
					op.store(dq[base+i*g.dm:], dqw[i*width:][:width])
				}
			}
			for i := range seq {
				off := kvBase + i*g.kvDM
				op.store(dk[off:], dkw[i*width:][:width])
				op.store(dv[off:], dvw[i*width:][:width])
			}
		}
	})
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		op := halfMHA{bf: dt == tensor.BF16}
		std.add(backend.OpMHA, dt, op.kernel(false))
		std.add(backend.OpMHABackward, dt, op.kernel(true))
	}
}
