// Package gkd evaluates the generalized divergence on softmax probabilities.
package gkd

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Kernel retains flat work boundaries for native vector logarithms. The
// reference backend uses a serial loop and scalar logarithms.
type Kernel struct {
	Parallel func(int, func(int, int))
	Log32    func(dst, src []float32)
}

func (k Kernel) Run(ctx *backend.Context, in []*tensor.Tensor, a backend.GKDAttrs, backward bool) ([]*tensor.Tensor, error) {
	n := 2
	if backward {
		n++
	}
	if len(in) != n || in[0].Ndim() == 0 || in[0].Numel() == 0 || !in[0].Shape().Equal(in[1].Shape()) || in[0].Dtype() != in[1].Dtype() {
		return nil, fmt.Errorf("gkd: need equal nonempty probability rows and %d inputs", n)
	}
	if !backward && a.StudentOnly {
		return nil, fmt.Errorf("gkd: StudentOnly is only valid for backward")
	}
	if a.Beta < 0 || a.Beta > 1 {
		return nil, fmt.Errorf("gkd: invalid beta %g", a.Beta)
	}
	if backward && (in[2].Ndim() != 0 || in[2].Dtype() != in[0].Dtype()) {
		return nil, fmt.Errorf("gkd: need matching scalar cotangent")
	}
	p, q := in[0].Contiguous(), in[1].Contiguous()
	if p.Dtype() == tensor.F32 {
		return run(k, ctx, in, p.Storage().F32(), q.Storage().F32(), a), nil
	}
	if p.Dtype() == tensor.F64 {
		return run(k, ctx, in, p.Storage().F64(), q.Storage().F64(), a), nil
	}
	return nil, fmt.Errorf("gkd: unsupported dtype %v", p.Dtype())
}

func data[T float32 | float64](t *tensor.Tensor) []T {
	if t.Dtype() == tensor.F32 {
		return any(t.Storage().F32()).([]T)
	}
	return any(t.Storage().F64()).([]T)
}

var termBuffers = tensor.NewPool()

func run[T float32 | float64](k Kernel, ctx *backend.Context, in []*tensor.Tensor, p, q []T, attrs backend.GKDAttrs) []*tensor.Tensor {
	x := in[0]
	n := x.Numel()
	inv := 1 / float64(n/x.Shape()[x.Ndim()-1])
	if len(in) == 3 {
		upstream := T(in[2].AtF64()) * T(inv)
		dq := tensor.NewOn(ctx.Device(), x.Dtype(), x.Shape())
		if attrs.StudentOnly {
			apply(k, p[:n], q[:n], nil, data[T](dq), attrs.Beta, upstream)
			return []*tensor.Tensor{dq}
		}
		dp := tensor.NewOn(ctx.Device(), x.Dtype(), x.Shape())
		apply(k, p[:n], q[:n], data[T](dp), data[T](dq), attrs.Beta, upstream)
		return []*tensor.Tensor{dp, dq}
	}
	// Preserve OpSum's ascending FP64 reduction and the rounded scalar
	// consumed by the final mean. Row partial sums would reassociate it.
	// Keep the native log kernel's flat partition for scalar tails.
	const limit = 1 << 20
	var terms []T
	if n > limit && k.Log32 != nil && x.Dtype() == tensor.F32 {
		terms = make([]T, n)
	} else {
		buf := termBuffers.Alloc(x.Dtype(), min(n, limit))
		defer termBuffers.Free(buf)
		terms = buf.([]T)
	}
	var total float64
	for off := 0; off < n; off += len(terms) {
		end := min(off+len(terms), n)
		dst := terms[:end-off]
		apply(k, p[off:end], q[off:end], dst, nil, attrs.Beta, 0)
		for _, v := range dst {
			total += float64(v)
		}
	}
	loss := tensor.NewOn(ctx.Device(), x.Dtype(), tensor.Shape{})
	loss.SetF64(float64(T(total)) * inv)
	return []*tensor.Tensor{loss}
}

// Forward fills dst with loss terms. Backward fills dq and optionally
// dst with the teacher gradient, reusing the same logarithm tiles.
func apply[T float32 | float64](k Kernel, p, q, dst, dq []T, beta float64, upstream T) {
	backward := dq != nil
	studentOnly := dst == nil
	work := func(lo, hi int) {
		// Tile at a multiple of all supported log vector widths. Only the
		// final tile of each worker can have a scalar remainder.
		const block = 1024
		var logs [3 * block]T
		for base := lo; base < hi; base += block {
			end := min(base+block, hi)
			a, b := p[base:end], q[base:end]
			lp, lq, lm := logs[:len(a)], logs[block:][:len(a)], logs[2*block:][:len(a)]
			if !studentOnly || beta == 1 {
				logInto(k, lp, a)
			}
			if !studentOnly || beta != 0 {
				logInto(k, lq, b)
			}
			if beta != 0 && beta != 1 {
				for i, v := range a {
					lm[i] = T(beta*float64(v-b[i]) + float64(b[i]))
				}
				logInto(k, lm, lm)
			}
			if studentOnly {
				gradient(nil, dq[base:end], a, b, lp, lq, lm, beta, upstream)
			} else if backward {
				gradient(dst[base:end], dq[base:end], a, b, lp, lq, lm, beta, upstream)
			} else {
				terms(dst[base:end], a, b, lp, lq, lm, beta)
			}
		}
	}
	if k.Parallel == nil {
		work(0, len(p))
	} else {
		k.Parallel(len(p), work)
	}
}

func logInto[T float32 | float64](k Kernel, dst, src []T) {
	if k.Log32 != nil {
		if s, ok := any(src).([]float32); ok {
			k.Log32(any(dst).([]float32), s)
			return
		}
	}
	if k.Parallel != nil {
		simd.LogExact(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = T(math.Log(float64(v)))
	}
}

func terms[T float32 | float64](dst, p, q, lp, lq, lm []T, beta float64) {
	switch beta {
	case 0:
		for i, v := range p {
			dst[i] = v * (lp[i] - lq[i])
		}
	case 1:
		for i, v := range q {
			dst[i] = v * (lq[i] - lp[i])
		}
	default:
		for i, v := range p {
			kp := T(v * (lp[i] - lm[i]))
			kq := T(q[i] * (lq[i] - lm[i]))
			dst[i] = T(beta*float64(kp) + float64(T((1-beta)*float64(kq))))
		}
	}
}

// Keep the composite graph's rounding points. In particular the log
// derivative divides by the probability even when softmax underflows.
func gradient[T float32 | float64](dp, dq, p, q, lp, lq, lm []T, beta float64, g T) {
	switch beta {
	case 0:
		for i, v := range p {
			a := T(g * v)
			if dp != nil {
				dp[i] = T(g*(lp[i]-lq[i])) + a/v
			}
			dq[i] = -a / q[i]
		}
	case 1:
		for i, v := range q {
			a := T(g * v)
			if dp != nil {
				dp[i] = -a / p[i]
			}
			dq[i] = T(g*(lq[i]-lp[i])) + a/v
		}
	default:
		gp, gq := T(g*T(beta)), T(g*T(1-beta))
		for i, v := range p {
			w := q[i]
			m := T(beta*float64(v-w) + float64(w))
			a, b := T(gp*v), T(gq*w)
			gm := (-b - a) / m
			diff := T(gm * T(beta))
			if dp != nil {
				dp[i] = (T(gp*(lp[i]-lm[i])) + diff) + a/v
			}
			dq[i] = ((T(gq*(lq[i]-lm[i])) + gm) - diff) + b/w
		}
	}
}
