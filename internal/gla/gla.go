// Package gla implements the gated linear attention recurrence and its adjoint.
package gla

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

var scratch = tensor.NewPool()

type scheduler func(int, int, func(int, int))

// Run provides a serial reference or distributes independent columns
// and rows through the supplied CPU scheduler.
func Run(ctx *backend.Context, in []*tensor.Tensor, backward bool, parallel scheduler) ([]*tensor.Tensor, error) {
	if parallel == nil {
		parallel = func(n, _ int, work func(int, int)) { work(0, n) }
	}

	count := 4
	if backward {
		count++
	}
	if len(in) != count {
		return nil, fmt.Errorf("gla: expected %d inputs", count)
	}
	for _, x := range in {
		if x == nil || x.Ndim() != 2 || x.Dtype() != in[0].Dtype() {
			return nil, fmt.Errorf("gla: expected rank-two matrices of one dtype")
		}
	}
	shape := in[0].Shape()
	if !shape.Equal(in[1].Shape()) || !shape.Equal(in[3].Shape()) || shape[0] != in[2].Shape()[0] || backward && !in[4].Shape().Equal(in[2].Shape()) {
		return nil, fmt.Errorf("gla: incompatible query, key, value, gate or gradient shape")
	}
	l, k, v := shape[0], shape[1], in[2].Shape()[1]
	dt := in[0].Dtype()
	if dt != tensor.F32 && dt != tensor.F64 {
		return nil, fmt.Errorf("gla: unsupported dtype %v", dt)
	}
	var out []*tensor.Tensor
	if backward {
		out = make([]*tensor.Tensor, 4)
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
		run[float32](in, out, l, k, v, parallel)
	} else {
		run[float64](in, out, l, k, v, parallel)
	}
	return out, nil
}

func values[T float32 | float64](x *tensor.Tensor) []T {
	s := x.Contiguous().Storage()
	if x.Dtype() == tensor.F32 {
		return any(s.F32()).([]T)
	}
	return any(s.F64()).([]T)
}

func run[T float32 | float64](in, out []*tensor.Tensor, l, k, v int, parallel scheduler) {
	q, key, val, gate := values[T](in[0]), values[T](in[1]), values[T](in[2]), values[T](in[3])
	if len(out) == 1 {
		scan(q, key, val, gate, values[T](out[0]), l, k, v, false, parallel, in[0].Dtype())
		return
	}
	g := values[T](in[4])
	dq, dk, dv, da := values[T](out[0]), values[T](out[1]), values[T](out[2]), values[T](out[3])
	// dV is a reverse scan with Q and K exchanged. Recompute the
	// adjoint here to keep its key reduction in ascending order.
	scan(key, q, g, gate, dv, l, k, v, true, parallel, in[0].Dtype())
	backwardRows(q, key, val, gate, g, dq, dk, da, l, k, v, parallel, in[0].Dtype())
}

// With R[t] = Q[t]ᵀ G[t] + gate[t+1] * R[t+1], each key i owns
// dQ[t,i] = S[t,i]·G[t], dK[t,i] = R[t,i]·V[t] and
// dGate[t,i] = R[t,i]·S[t-1,i]. The initial state is zero.
func backwardRows[T float32 | float64](q, key, val, gate, g, dq, dk, da []T, l, k, v int, parallel scheduler, dt tensor.Dtype) {
	// Recompute one key row at a time. For long sequences save just
	// the boundary states and replay a block into a short history.
	block := l
	if l >= 256 {
		block = int(math.Sqrt(float64(l)))
	}
	blocks := (l + block - 1) / block
	parallel(k, l*v*4, func(lo, hi int) {
		buf := scratch.Alloc(dt, (block+blocks+1)*v).([]T)
		defer scratch.Free(buf)
		ds := buf[:v]
		history := buf[v : (block+2)*v]
		boundary := buf[(block+2)*v:]
		for i := lo; i < hi; i++ {
			for part := 0; part < blocks-1; part++ {
				end := (part + 1) * block
				state := boundary[part*v:][:v]
				if part != 0 {
					copy(state, boundary[(part-1)*v:][:v])
				}
				for t := part * block; t < end; t++ {
					advance(state, state, val[t*v:][:v], key, gate, t, i, k)
				}
			}
			for part := blocks - 1; part >= 0; part-- {
				start := part * block
				end := min(start+block, l)
				if part > 0 {
					copy(history[:v], boundary[(part-1)*v:][:v])
				}
				for t := start; t < end; t++ {
					off := (t - start) * v
					advance(history[off+v:][:v], history[off:][:v], val[t*v:][:v], key, gate, t, i, k)
				}
				for t := end - 1; t >= start; t-- {
					r := t*k + i
					off := (t - start) * v
					prev, cur := history[off:][:v], history[off+v:][:v]
					gr, vr := g[t*v:][:v], val[t*v:][:v]
					var queryGrad, keyGrad float64
					var gateGrad T
					for j, x := range gr {
						d := T(q[r] * x)
						if t+1 < l {
							d += T(ds[j] * gate[r+k])
						}
						ds[j] = d
						queryGrad += float64(x) * float64(cur[j])
						keyGrad += float64(d) * float64(vr[j])
						if t > 0 {
							gateGrad += T(d * prev[j])
						}
					}
					dq[r], dk[r], da[r] = T(queryGrad), T(keyGrad), gateGrad
				}
			}
		}
	})
}

func advance[T float32 | float64](dst, prev, val, key, gate []T, t, i, k int) {
	r := t*k + i
	if t == 0 {
		for j, x := range val {
			dst[j] = key[r] * x
		}
		return
	}
	for j, x := range val {
		dst[j] = T(prev[j]*gate[r]) + T(key[r]*x)
	}
}

// Compute one strip of the state at a time. The reverse recurrence
// uses the next gate, so neither direction reads the first gate.
func scan[T float32 | float64](q, key, val, gate, out []T, l, k, v int, reverse bool, parallel scheduler, dt tensor.Dtype) {
	const width = 8
	start, step := 0, 1
	if reverse {
		start, step = l-1, -1
	}
	parallel((v+width-1)/width, l*k*width, func(lo, hi int) {
		state := scratch.Alloc(dt, k*width).([]T)
		defer scratch.Free(state)
		for tile := lo; tile < hi; tile++ {
			col := tile * width
			n := min(v-col, width)
			for t := start; t >= 0 && t < l; t += step {
				var sums [width]float64
				src := val[t*v+col:][:n]
				qr, kr := q[t*k:][:k], key[t*k:][:k]
				if t == start {
					for i, x := range qr {
						row := state[i*width:][:n]
						for j, y := range src {
							row[j] = kr[i] * y
							sums[j] += float64(x) * float64(row[j])
						}
					}
				} else {
					at := t
					if reverse {
						at++
					}
					gates := gate[at*k:][:k]
					if n == width {
						sums = scanEight(state, qr, kr, src, gates)
					} else {
						for i, x := range qr {
							row := state[i*width:][:n]
							for j, y := range src {
								row[j] = T(row[j]*gates[i]) + T(kr[i]*y)
								sums[j] += float64(x) * float64(row[j])
							}
						}
					}
				}
				for j := range n {
					out[t*v+col+j] = T(sums[j])
				}
			}
		}
	})
}

// Round both products before the state addition, matching the
// individual multiply and outer product on the composite tape.
func scanEight[T float32 | float64](state, q, k, v, gate []T) (s [8]float64) {
	_ = v[7]
	for i, x := range q {
		a, b := gate[i], k[i]
		r := state[i*8:][:8]
		r[0] = T(r[0]*a) + T(b*v[0])
		r[1] = T(r[1]*a) + T(b*v[1])
		r[2] = T(r[2]*a) + T(b*v[2])
		r[3] = T(r[3]*a) + T(b*v[3])
		r[4] = T(r[4]*a) + T(b*v[4])
		r[5] = T(r[5]*a) + T(b*v[5])
		r[6] = T(r[6]*a) + T(b*v[6])
		r[7] = T(r[7]*a) + T(b*v[7])
		s[0] += float64(x) * float64(r[0])
		s[1] += float64(x) * float64(r[1])
		s[2] += float64(x) * float64(r[2])
		s[3] += float64(x) * float64(r[3])
		s[4] += float64(x) * float64(r[4])
		s[5] += float64(x) * float64(r[5])
		s[6] += float64(x) * float64(r[6])
		s[7] += float64(x) * float64(r[7])
	}
	return s
}
