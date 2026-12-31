package deltarule

import "github.com/jxsl13/goai/tensor"

//go:noescape
func step4(row, key, q, val, beta, alpha, out *float32, k int, reverse, first bool)

func (a rule[T]) quad() bool {
	return a.dtype == tensor.F32 && a.v >= 32 && a.v%4 == 0 && a.k >= 16
}

// Four adjacent value channels share each key and query load. Independent
// FP64 accumulators keep the scalar order along the key dimension.
func (a rule[T]) step(row []float32, t, r int, y, out []T) {
	var alpha, dst *float32
	if a.alpha != nil && t != 0 {
		alpha = &any(a.alpha).([]float32)[t]
	}
	if out != nil {
		dst = &any(out).([]float32)[t*a.v+r]
	}
	val := a.val
	if y != nil {
		val = y
	}
	step4(&row[0], &any(a.key).([]float32)[t*a.k], &any(a.q).([]float32)[t*a.k], &any(val).([]float32)[t*a.v+r], &any(a.beta).([]float32)[t], alpha, dst, a.k, y != nil, t == 0)
}

func (a rule[T]) forward4(out []T, parallel scheduler) {
	parallel(a.v/4, a.l*a.k*16, func(lo, hi int) {
		row := scratch.Alloc(a.dtype, 4*a.k).([]float32)
		defer scratch.Free(row)
		for h := lo; h < hi; h++ {
			for t := range a.l {
				a.step(row, t, h*4, nil, out)
			}
		}
	})
}

// The scalar block reader expects value-major rows at the boundaries.
func unpack4(dst, row []float32, k int) {
	for j := range k {
		x := [4]float32(row[j*4:])
		dst[j], dst[k+j], dst[2*k+j], dst[3*k+j] = x[0], x[1], x[2], x[3]
	}
}

func (a rule[T]) boundaries4(states, adjoints, g []T, blocks, span int, parallel scheduler) {
	parallel(a.v/4, a.l*a.k*16, func(lo, hi int) {
		row := scratch.Alloc(a.dtype, 4*a.k).([]float32)
		defer scratch.Free(row)
		stride := a.v * a.k
		for h := lo; h < hi; h++ {
			r := h * 4
			for part := 0; part < blocks-1; part++ {
				for t := part * span; t < (part+1)*span; t++ {
					a.step(row, t, r, nil, nil)
				}
				unpack4(any(states).([]float32)[part*stride+r*a.k:], row, a.k)
			}
			clear(row)
			for part := blocks - 1; part > 0; part-- {
				for t := min(a.l, (part+1)*span) - 1; t >= part*span; t-- {
					a.step(row, t, r, g, nil)
				}
				unpack4(any(adjoints).([]float32)[(part-1)*stride+r*a.k:], row, a.k)
			}
		}
	})
}

//go:noescape
func gradient4(ds, cur, prev, q, key, y, write, beta, err, dv, db, alpha, da *float32, query, writeKey, readKey *float64, k int, first bool)

func (a rule[T]) gradient(ds, cur, prev, g, writes, errors, dv, db, da []T, query, writeKey, readKey []float64, i, t, r int) {
	var alpha, gate *float32
	if a.alpha != nil {
		alpha = &any(a.alpha).([]float32)[t]
		gate = &any(da).([]float32)[t]
	}
	off := i * a.k
	gradient4(&any(ds).([]float32)[0], &any(cur).([]float32)[0], &any(prev).([]float32)[0],
		&any(a.q).([]float32)[t*a.k], &any(a.key).([]float32)[t*a.k],
		&any(g).([]float32)[t*a.v+r], &any(writes).([]float32)[i], &any(a.beta).([]float32)[t], &any(errors).([]float32)[i],
		&any(dv).([]float32)[t*a.v+r], &any(db).([]float32)[t], alpha, gate,
		&query[off], &writeKey[off], &readKey[off], a.k, t == 0)
}
