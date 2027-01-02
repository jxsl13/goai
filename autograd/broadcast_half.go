package autograd

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// A bias or scale may have leading singleton dimensions. The remaining
// dimensions must match a contiguous suffix of the output shape.
func isBroadcastSuffix(out, in tensor.Shape) bool {
	for len(in) > 0 && in[0] == 1 {
		in = in[1:]
	}
	return len(in) > 0 && len(in) <= len(out) && out[len(out)-len(in):].Equal(in)
}

// Preserve the old SetF64 rounding after every row, even when a wider
// running sum would be more accurate. Each column has its own recurrence.
func halfBroadcastSum(dst, src []uint16, dt tensor.Dtype) {
	const tile = 512
	var x, y [tile]float32
	for i := halfSumPrefix(dst, src, dt); i < len(dst); i += tile {
		end := min(i+tile, len(dst))
		d := dst[i:end]
		a, b := x[:len(d)], y[:len(d)]
		for off := 0; off < len(src); off += len(dst) {
			row := src[off+i : off+end]
			if dt == tensor.F16 {
				half.WidenF16Words(a, d)
				half.WidenF16Words(b, row)
			} else {
				half.WidenBF16Words(a, d)
				half.WidenBF16Words(b, row)
			}
			for j, v := range a {
				a[j] = float32(float64(v) + float64(b[j]))
			}
			if dt == tensor.F16 {
				half.NarrowF16Words(d, a)
			} else {
				half.NarrowBF16Words(d, a)
			}
		}
	}
}
