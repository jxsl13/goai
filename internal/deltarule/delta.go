// Package deltarule implements DeltaNet's normalized memory update and its adjoint.
package deltarule

import (
	"fmt"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type scheduler func(int, int, func(int, int))

var scratch = tensor.NewPool()

// Run accepts normalized queries and keys, values, beta and optional
// alpha. Backward takes a final output cotangent in addition.
func Run(ctx *backend.Context, in []*tensor.Tensor, backward bool, parallel scheduler) ([]*tensor.Tensor, error) {
	if parallel == nil {
		parallel = func(n, _ int, work func(int, int)) { work(0, n) }
	}
	count := len(in)
	if backward {
		count--
	}
	if count != 4 && count != 5 {
		return nil, fmt.Errorf("delta rule: expected four or five operands")
	}
	for _, x := range in {
		if x == nil || x.Ndim() != 2 || x.Dtype() != in[0].Dtype() {
			return nil, fmt.Errorf("delta rule: expected rank-two matrices of one dtype")
		}
	}
	shape := in[0].Shape()
	l, k, v := shape[0], shape[1], in[2].Shape()[1]
	if !in[1].Shape().Equal(shape) || in[2].Shape()[0] != l || backward && !in[count].Shape().Equal(in[2].Shape()) {
		return nil, fmt.Errorf("delta rule: incompatible query, key, value or gradient shape")
	}
	for _, gate := range in[3:count] {
		if gate.Shape()[0] != l || gate.Shape()[1] != 1 {
			return nil, fmt.Errorf("delta rule: gates must have shape [%d,1]", l)
		}
	}
	dt := in[0].Dtype()
	if dt != tensor.F32 && dt != tensor.F64 {
		return nil, fmt.Errorf("delta rule: unsupported dtype %v", dt)
	}
	var out []*tensor.Tensor
	if backward {
		out = make([]*tensor.Tensor, count)
		for i := range out {
			out[i] = tensor.NewOn(ctx.Device(), dt, in[i].Shape())
		}
	} else {
		out = []*tensor.Tensor{tensor.NewOn(ctx.Device(), dt, in[2].Shape())}
	}
	if l == 0 || k == 0 || v == 0 {
		return out, nil
	}
	if dt == tensor.F32 {
		run[float32](in, out, l, k, v, count, parallel)
	} else {
		run[float64](in, out, l, k, v, count, parallel)
	}
	return out, nil
}

func data[T float32 | float64](x *tensor.Tensor) []T {
	s := x.Contiguous().Storage()
	if x.Dtype() == tensor.F32 {
		return any(s.F32()).([]T)
	}
	return any(s.F64()).([]T)
}

type rule[T float32 | float64] struct {
	q, key, val, beta, alpha []T
	l, k, v                  int
	dtype                    tensor.Dtype
}

func run[T float32 | float64](in, out []*tensor.Tensor, l, k, v, count int, parallel scheduler) {
	a := rule[T]{q: data[T](in[0]), key: data[T](in[1]), val: data[T](in[2]), beta: data[T](in[3]), l: l, k: k, v: v, dtype: in[0].Dtype()}
	if count == 5 {
		a.alpha = data[T](in[4])
	}
	if len(out) == 1 {
		dst := data[T](out[0])
		if a.quad() {
			a.forward4(dst, parallel)
			return
		}
		parallel(v, l*k*4, func(lo, hi int) {
			row := scratch.Alloc(a.dtype, k).([]T)
			defer scratch.Free(row)
			for r := lo; r < hi; r++ {
				for t := range l {
					a.advance(row, row, t, r)
					q := a.q[t*k:][:k]
					var sum float64
					for j, x := range row {
						sum += float64(x) * float64(q[j])
					}
					dst[t*v+r] = T(sum)
				}
			}
		})
		return
	}
	var da []T
	if count == 5 {
		da = data[T](out[4])
	}
	a.backward(data[T](in[count]), data[T](out[0]), data[T](out[1]), data[T](out[2]), data[T](out[3]), da, parallel)
}

// Advance one value row. dst can be the previous row. Preserve each
// rounded multiplication in the original sequence of operations.
func (a rule[T]) advance(dst, prev []T, t, r int) (err, write T) {
	key := a.key[t*a.k:][:a.k]
	err = a.val[t*a.v+r]
	if t == 0 {
		write = err * a.beta[0]
		for j, x := range key {
			dst[j] = write * x
		}
		return
	}
	var pred float64
	for j, x := range key {
		z := prev[j]
		if a.alpha != nil {
			z *= a.alpha[t]
		}
		dst[j] = z
		pred += float64(z) * float64(x)
	}
	err -= T(pred)
	write = err * a.beta[t]
	for j, x := range key {
		dst[j] += T(write * x)
	}
	return
}

// A memory row and its adjoint are independent recurrences. The
// adjoint needs keys, queries, gates and the upstream gradient, but
// never reads the forward state. Save both at time block boundaries,
// then differentiate disjoint token ranges without partial reductions.
func (a rule[T]) backward(g, dq, dk, dv, db, da []T, parallel scheduler) {
	l, k, v := a.l, a.k, a.v
	// At least eight steps per block. The last bound keeps boundary
	// storage at or below two [length,key width] matrices.
	blocks := min(8, runtime.GOMAXPROCS(0), l/8, 1+l/v)
	if blocks < 2 || l*k*v < 1<<15 {
		a.block(g, dq, dk, dv, db, da, 0, l, nil, nil)
		return
	}
	span := (l + blocks - 1) / blocks
	blocks = (l + span - 1) / span
	stride := v * k
	size := (blocks - 1) * stride
	buf := scratch.Alloc(a.dtype, 2*size).([]T)
	defer scratch.Free(buf)
	states, adjoints := buf[:size], buf[size:]
	if a.quad() {
		a.boundaries4(states, adjoints, g, blocks, span, parallel)
	} else {
		parallel(v, l*k*4, func(lo, hi int) {
			row := scratch.Alloc(a.dtype, k).([]T)
			defer scratch.Free(row)
			for r := lo; r < hi; r++ {
				for t := 0; t < (blocks-1)*span; t++ {
					a.advance(row, row, t, r)
					if (t+1)%span == 0 {
						copy(states[((t+1)/span-1)*stride+r*k:][:k], row)
					}
				}
				clear(row)
				for t := l - 1; t >= span; t-- {
					a.reverse(row, g[t*v+r], t)
					if t%span == 0 {
						copy(adjoints[(t/span-1)*stride+r*k:][:k], row)
					}
				}
			}
		})
	}
	parallel(blocks, span*k*v*6, func(lo, hi int) {
		for part := lo; part < hi; part++ {
			var start, end []T
			if part > 0 {
				start = states[(part-1)*stride:][:stride]
			}
			if part+1 < blocks {
				end = adjoints[part*stride:][:stride]
			}
			a.block(g, dq, dk, dv, db, da, part*span, min((part+1)*span, l), start, end)
		}
	})
}

// Given the state gradient from the next step, add the current read,
// then propagate through the error correction and optional decay.
func (a rule[T]) reverse(ds []T, y T, t int) {
	off := t * a.k
	var sum float64
	for j, x := range a.key[off:][:a.k] {
		ds[j] += T(y * a.q[off+j])
		sum += float64(ds[j]) * float64(x)
	}
	de := T(sum) * a.beta[t]
	for j, x := range a.key[off:][:a.k] {
		ds[j] += T(-de * x)
		if a.alpha != nil {
			ds[j] *= a.alpha[t]
		}
	}
}

// Visit value channels in order. Only one row's within-block history
// is live, and the two contributions to the key gradient round separately.
func (a rule[T]) block(g, dq, dk, dv, db, da []T, start, end int, initial, carry []T) {
	l, k, v := end-start, a.k, a.v
	n := l * k
	accum := scratch.Alloc(tensor.F64, 3*n).([]float64)
	defer scratch.Free(accum)
	query, writeKey, readKey := accum[:n], accum[n:2*n], accum[2*n:]
	buf := scratch.Alloc(a.dtype, n+2*k+2*l).([]T)
	defer scratch.Free(buf)
	states, ds, errors, writes := buf[:n+k], buf[n+k:n+2*k], buf[n+2*k:n+2*k+l], buf[n+2*k+l:]
	vector := a.quad() && k%4 == 0
	for r := range v {
		if initial != nil {
			copy(states[:k], initial[r*k:][:k])
		}
		for i := range l {
			t := start + i
			errors[i], writes[i] = a.advance(states[(i+1)*k:][:k], states[i*k:][:k], t, r)
		}
		if carry == nil {
			clear(ds)
		} else {
			copy(ds, carry[r*k:][:k])
		}
		for i := l - 1; i >= 0; i-- {
			t := start + i
			off := i * k
			y := g[t*v+r]
			qr, kr := a.q[t*k:][:k], a.key[t*k:][:k]
			prev, cur := states[off:][:k], states[off+k:][:k]
			if vector {
				a.gradient(ds, cur, prev, g, writes, errors, dv, db, da, query, writeKey, readKey, i, t, r)
				continue
			}
			var dwrite float64
			for j, x := range kr {
				query[off+j] += float64(y) * float64(cur[j])
				ds[j] += T(y * qr[j])
				dwrite += float64(ds[j]) * float64(x)
				writeKey[off+j] += float64(writes[i]) * float64(ds[j])
			}
			de := T(dwrite) * a.beta[t]
			dv[t*v+r] = de
			db[t] += T(T(dwrite) * errors[i])
			if t == 0 {
				continue
			}
			for j, x := range kr {
				z := prev[j]
				if a.alpha != nil {
					z *= a.alpha[t]
				}
				readKey[off+j] += float64(-de) * float64(z)
				ds[j] += T(-de * x)
				if a.alpha != nil {
					da[t] += T(ds[j] * prev[j])
					ds[j] *= a.alpha[t]
				}
			}
		}
	}
	for i := range n {
		dq[start*k+i] = T(query[i])
		dk[start*k+i] = T(writeKey[i]) + T(readKey[i])
	}
}
