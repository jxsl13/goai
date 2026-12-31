package hostdora

import (
	"math"
	"slices"
	"testing"
)

// Check both separate tape buffers and in-place workspace writes against
// an independent column-at-a-time oracle, including unaligned band tails.
func TestColumnBits(t *testing.T) {
	const rows, lo = 37, 3
	for _, width := range []int{1, 31, 32, 33, 63, 64, 71, 128, 259} {
		cols := width + lo + 1
		for _, zero := range []bool{false, true} {
			for _, workspace := range []bool{false, true} {
				data := func(n, seed int) []float32 {
					a := make([]float32, n)
					for i := range a {
						a[i] = float32(math.Sin(float64(i*seed + 17)))
					}
					return a
				}
				product, base, g := data(rows*cols, 11), data(rows*cols, 3), data(rows*cols, 7)
				m := data(width, 5)
				alpha := 1.0
				if workspace {
					alpha = -0.73123456789
				} else {
					base = nil
				}
				if zero {
					for i := range rows {
						product[i*cols+lo] = 0
						if workspace {
							base[i*cols+lo] = 0
						}
					}
				}
				weight, v := slices.Clone(g), slices.Clone(product)
				norms := make([]float64, width)
				Weights(weight, v, base, m, norms, alpha, rows, cols, lo, lo+width)
				dv := slices.Clone(g)
				dm := data(width, 9)
				if workspace {
					Gradient(dv, v, dv, m, dm, norms, make([]float64, width), make([]float64, width), float32(alpha), rows, cols, lo, lo+width)
				} else {
					Gradient(dv, v, g, m, dm, nil, nil, nil, 1, rows, cols, lo, lo+width)
				}
				check := func(got, want float32, idx int) {
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("width=%d zero=%t workspace=%t index=%d got %08x want %08x", width, zero, workspace, idx, math.Float32bits(got), math.Float32bits(want))
					}
				}
				for j := range cols {
					var ss, dot float64
					for i := range rows {
						k := i*cols + j
						if j < lo || j >= lo+width {
							check(weight[k], g[k], k)
							check(dv[k], g[k], k)
							check(v[k], product[k], k)
							continue
						}
						x := product[k]
						if workspace {
							x = float32(alpha*float64(x) + float64(base[k]))
						}
						check(v[k], x, k)
						ss += float64(x) * float64(x)
						dot += float64(g[k]) * float64(x)
					}
					if j < lo || j >= lo+width {
						continue
					}
					n := math.Sqrt(ss)
					mag := float64(m[j-lo])
					var dmag float32
					if n != 0 {
						dmag = float32(dot / n)
					}
					check(dm[j-lo], dmag, j)
					for i := range rows {
						k := i*cols + j
						var y, d float32
						if n != 0 {
							y = float32(mag * float64(v[k]) / n)
							d = float32(mag / n * (float64(g[k]) - float64(v[k])*dot/(n*n)))
						}
						check(weight[k], y, k)
						check(dv[k], d*float32(alpha), k)
					}
				}
			}
		}
	}
}
