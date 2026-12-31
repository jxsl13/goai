package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// loadAdafactorGradient gathers in logical row order. The parameter is
// untouched until all gradient reads are complete, even for aliased views.
func loadAdafactorGradient(g *tensor.Tensor, u []float64) bool {
	if g.IsContiguous() && g.Dtype().IsFloat16() {
		if len(u) < parStepMinElems || parallel.Workers() == 1 {
			adafactorLoadHalf(g, u, 0, len(u))
			return true
		}
		parStep(len(u), func(lo, hi int) { adafactorLoadHalf(g, u, lo, hi) })
		return true
	}
	if g.Ndim() != 2 {
		return false
	}
	adafactorGather(g, u)
	return true
}

func adafactorLoadHalf(g *tensor.Tensor, u []float64, lo, hi int) {
	var buf [stepTile]float32
	for base := lo; base < hi; base += stepTile {
		end := min(base+stepTile, hi)
		vals := loadStepTile(g, base, end, buf[:end-base])
		for j, v := range vals {
			u[base+j] = float64(v)
		}
	}
}

func adafactorGather(g *tensor.Tensor, u []float64) {
	rows, cols := g.Shape()[0], g.Shape()[1]
	rs, cs := g.Strides()[0], g.Strides()[1]
	parStepRows(rows, len(u), func(lo, hi int) {
		off := g.Offset() + lo*rs
		dst := u[lo*cols : hi*cols]
		switch g.Dtype() {
		case tensor.F32:
			strided.GatherMatrix(dst, g.Storage().F32(), hi-lo, cols, cols, rs, cs, off)
		case tensor.F64:
			strided.GatherMatrix(dst, g.Storage().F64(), hi-lo, cols, cols, rs, cs, off)
		default:
			const height, width = 16, 64
			var buf [height * width]float32
			for i := lo; i < hi; i += height {
				nr := min(height, hi-i)
				for j := 0; j < cols; j += width {
					nc := min(width, cols-j)
					half.WidenMatrix(buf[:], g.Storage().U16(), nr, nc, width, rs, cs, g.Offset()+i*rs+j*cs, g.Dtype() == tensor.BF16)
					for r := range nr {
						for c, v := range buf[r*width : r*width+nc] {
							u[(i+r)*cols+j+c] = float64(v)
						}
					}
				}
			}
		}
	})
}

// Each row writes disjoint updates. Keep the existing reciprocal and
// square root order so clipping sees the same FP64 values.
func adafactorRows[T float32 | float64](u []float64, g []T, r, c []float64, inv float64, lo, hi int) {
	for i := lo; i < hi; i++ {
		ri := r[i] * inv
		base := i * len(c)
		for j, cv := range c {
			u[base+j] = float64(g[base+j]) / math.Sqrt(ri*cv)
		}
	}
}

func adafactorApply[T float32 | float64](p []T, u []float64, alpha, clip float64) {
	for i, v := range p {
		p[i] = T(float64(v) - alpha*(u[i]/clip))
	}
}

func adafactorHalf(p *tensor.Tensor, u []float64, alpha, clip float64, lo, hi int) {
	var buf [stepTile]float32
	for base := lo; base < hi; base += stepTile {
		end := min(base+stepTile, hi)
		vals := loadStepTile(p, base, end, buf[:end-base])
		adafactorApply(vals, u[base:end], alpha, clip)
		storeStepTile(p, base, end, vals)
	}
}

// Process four independent row sums together. Fold their contributions
// into each column in the original order before writing it back once.
func adafactorSums[T float32 | float64](g []T, rows, cols []float64, eps float64) {
	width := len(cols)
	i := 0
	for ; i+3 < len(rows); i += 4 {
		a, b := g[i*width:(i+1)*width], g[(i+1)*width:(i+2)*width]
		c, d := g[(i+2)*width:(i+3)*width], g[(i+3)*width:(i+4)*width]
		var sa, sb, sc, sd float64
		for j := range cols {
			va, vb, vc, vd := float64(a[j]), float64(b[j]), float64(c[j]), float64(d[j])
			aa, bb, cc, dd := va*va+eps, vb*vb+eps, vc*vc+eps, vd*vd+eps
			sa += aa
			sb += bb
			sc += cc
			sd += dd
			cols[j] = cols[j] + aa + bb + cc + dd
		}
		rows[i], rows[i+1], rows[i+2], rows[i+3] = sa, sb, sc, sd
	}
	for ; i < len(rows); i++ {
		var sum float64
		for j, val := range g[i*width : (i+1)*width] {
			v := float64(val)
			sq := v*v + eps
			sum += sq
			cols[j] += sq
		}
		rows[i] = sum
	}
}
