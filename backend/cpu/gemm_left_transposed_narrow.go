package cpu

import "github.com/jxsl13/goai/tensor"

func matmulLeftTransposedNarrow(a, b, out *tensor.Tensor, m, k, n int) bool {
	if n == 4 && gemmLeftTransposedQuad(a, b, out, m, k) {
		return validNarrowMatmulResult(out)
	}
	bt, err := b.Transpose(0, 1)
	if err != nil {
		return false
	}
	bt = matContiguous(bt)
	if a.Dtype() == tensor.F64 {
		gemmLeftTransposedNarrow(a.Storage().F64()[a.Offset():], bt.Storage().F64()[bt.Offset():],
			out.Storage().F64(), a.Strides()[1], m, k, n)
		return true
	}
	dst := out.Storage().F32()[:m*n]
	gemmLeftTransposedNarrow(a.Storage().F32()[a.Offset():], bt.Storage().F32()[bt.Offset():],
		dst, a.Strides()[1], m, k, n)
	return validNarrowMatmulResult(out)
}

func validNarrowMatmulResult(out *tensor.Tensor) bool {
	// Float64 is checked by the caller, which also handles its AMX route.
	if out.Dtype() != tensor.F32 {
		return true
	}
	// Swapped multiplication operands can select different NaN payloads.
	for _, value := range out.Storage().F32()[:out.Numel()] {
		if value != value {
			return false
		}
	}
	return true
}

// Read adjacent physical A rows by accumulating across output rows. Only the
// narrow right operand is transposed, and each C value sums in feature order.
func gemmLeftTransposedNarrow[T float32 | float64](a, bt, dst []T, stride, m, k, n int) {
	parallelWork(m, k*n, func(lo, hi int) {
		width := hi - lo
		acc := getF64(2 * width)
		defer putF64(acc)
		first, second := (*acc)[:width], (*acc)[width:]
		col := 0
		for ; col+1 < n; col += 2 {
			if col != 0 {
				clear(*acc)
			}
			gemvPairToF64(bt[col*k:][:k], bt[(col+1)*k:][:k], a, first, second, k, stride, lo, hi)
			for i, value := range first {
				base := (lo+i)*n + col
				dst[base], dst[base+1] = T(value), T(second[i])
			}
		}
		if col < n {
			clear(first)
			gemvColsToF64(bt[col*k:][:k], a, first, k, stride, lo, hi)
			for i, value := range first {
				dst[(lo+i)*n+col] = T(value)
			}
		}
	})
}

// Retain two output accumulators per row and share each load from A.
func gemvPairToF64[T float32 | float64](u, v, a []T, first, second []float64, k, stride, lo, hi int) {
	done := gemvPairF64Prefix(u, v, a, first, second, k, stride, lo, hi)
	lo += done
	if lo == hi {
		return
	}
	first, second = first[done:], second[done:]
	p := 0
	for ; p+3 < k; p += 4 {
		u0, u1, u2, u3 := float64(u[p]), float64(u[p+1]), float64(u[p+2]), float64(u[p+3])
		v0, v1, v2, v3 := float64(v[p]), float64(v[p+1]), float64(v[p+2]), float64(v[p+3])
		a0, a1 := a[p*stride+lo:p*stride+hi], a[(p+1)*stride+lo:(p+1)*stride+hi]
		a2, a3 := a[(p+2)*stride+lo:(p+2)*stride+hi], a[(p+3)*stride+lo:(p+3)*stride+hi]
		for i, value := range a0 {
			x0, x1, x2, x3 := float64(value), float64(a1[i]), float64(a2[i]), float64(a3[i])
			s, t := first[i], second[i]
			s += x0 * u0
			s += x1 * u1
			s += x2 * u2
			s += x3 * u3
			t += x0 * v0
			t += x1 * v1
			t += x2 * v2
			t += x3 * v3
			first[i], second[i] = s, t
		}
	}
	for ; p < k; p++ {
		up, vp := float64(u[p]), float64(v[p])
		for i, value := range a[p*stride+lo : p*stride+hi] {
			x := float64(value)
			first[i] += x * up
			second[i] += x * vp
		}
	}
}
