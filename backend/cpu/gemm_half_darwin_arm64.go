package cpu

import (
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func packWidenedAMXRows(dst *float64, src *float32, width, features, stride int)

//go:noescape
func narrowAMXTileF32(dst *float32, src *float64, stride, rows int)

//go:noescape
func storeAMXF16(dst *uint16, src *float64, stride int) (ok bool)

//go:noescape
func storeAMXBF16(dst *uint16, src *float64, stride int) (ok bool)

func init() {
	if bf16amx.Available() {
		halfAMX = halfMatMulAMX
	}
}

// Pack the left input once. Each worker widens one right panel and
// narrows one output tile directly into the destination, including for
// the two transposed products in a matrix backward pass.
func halfMatMulAMX(a, b, out *tensor.Tensor, m, k, n int) bool {
	const rows, cols = 16, 32
	if m%rows != 0 || n%cols != 0 || k%4 != 0 || k < 16 || k > 16384 || m*k*n < 1<<18 {
		return false
	}
	if (a.Strides()[0] != 1 && a.Strides()[1] != 1) || (b.Strides()[0] != 1 && b.Strides()[1] != 1) {
		return false
	}
	// Cap the shared left panel at the existing 16 MiB cache budget.
	band := min(m, (maxCachedAMXScratch/k)&^(rows-1))
	left := borrowF64AMXScratch(band * k)
	defer releaseF64AMXScratch(left)
	packed := alignF64GemmPanel(*left, band*k)
	for first := 0; first < m; first += band {
		halfAMXBand(a, b, out, packed, first, min(band, m-first), k, n)
	}
	return true
}

func halfAMXBand(a, b, out *tensor.Tensor, packed []float64, first, m, k, n int) {
	const rows, cols = 16, 32
	bf := a.Dtype() == tensor.BF16
	dst := out.Storage().U16()[first*n:][:m*n]
	nativeBF := bf && half.NativeBF16()
	parallelWork(m/rows, rows*k, func(lo, hi int) {
		for i := lo * rows; i < hi*rows; i += rows {
			packHalfAMX(packed[i*k:][:rows*k], a.Storage().U16()[a.Offset()+(first+i)*a.Strides()[0]:], rows, k, a.Strides()[0], a.Strides()[1], bf)
		}
	})
	parallelWork(n/cols, cols*m*k, func(lo, hi int) {
		buf := getF64GemmPack((k+rows)*cols + 32)
		defer putF64GemmPack(buf)
		aligned := alignF64GemmPanel(*buf, (k+rows)*cols)
		panel, tile := aligned[:k*cols], aligned[k*cols:]
		var tmp [rows * cols]float32
		for j := lo * cols; j < hi*cols; j += cols {
			packHalfAMX(panel, b.Storage().U16()[b.Offset()+j*b.Strides()[1]:], cols, k, b.Strides()[1], b.Strides()[0], bf)
			for i := 0; i < m; i += rows {
				bf16amx.TileF64(&packed[i*k], &panel[0], &tile[0], k, cols)
				// One 16 x 32 tile, with the same FP64 -> FP32 -> half
				// rounding as the portable path. Replay exceptional tiles.
				if nativeBF {
					if storeAMXBF16(&dst[i*n+j], &tile[0], n) {
						continue
					}
				} else if !bf && storeAMXF16(&dst[i*n+j], &tile[0], n) {
					continue
				}
				narrowAMXTileF32(&tmp[0], &tile[0], cols, rows)
				if !simd.AllFiniteF32(tmp[:]) {
					for r := range rows {
						storeHalfProduct(dst[(i+r)*n+j:][:cols], tile[r*cols:][:cols], a, b, first+i+r, j, k)
					}
					continue
				}
				for r := range rows {
					d := dst[(i+r)*n+j:][:cols]
					if bf {
						half.NarrowBF16Words(d, tmp[r*cols:][:cols])
					} else {
						half.NarrowF16Words(d, tmp[r*cols:][:cols])
					}
				}
			}
		}
	})
}

//go:noescape
func packHalfRowsF16(dst *float64, src *uint16, width, k, stride int) (ok bool)

//go:noescape
func packHalfRowsBF16(dst *float64, src *uint16, width, k, stride int) (ok bool)

//go:noescape
func packHalfTransposeF16(dst *float64, src *uint16, width, k, stride int) (ok bool)

//go:noescape
func packHalfTransposeBF16(dst *float64, src *uint16, width, k, stride int) (ok bool)

// width is 16 or 32. Each feature block is a positive multiple of
// four, so both existing FP32 packers can consume it without padding.
func packHalfAMX(dst []float64, src []uint16, width, k, lanes, features int, bf bool) {
	if lanes == 1 {
		_ = src[(k-1)*features+width-1]
		_ = dst[k*width-1]
		if bf {
			if packHalfRowsBF16(&dst[0], &src[0], width, k, features) {
				return
			}
		} else if packHalfRowsF16(&dst[0], &src[0], width, k, features) {
			return
		}
	}
	if features == 1 && k%8 == 0 {
		_ = src[(width-1)*lanes+k-1]
		_ = dst[k*width-1]
		if bf {
			if packHalfTransposeBF16(&dst[0], &src[0], width, k, lanes) {
				return
			}
		} else if packHalfTransposeF16(&dst[0], &src[0], width, k, lanes) {
			return
		}
	}
	const block = 32
	var tmp [32 * block]float32
	for p := 0; p < k; p += block {
		size := min(block, k-p)
		rows, cols, stride := size, width, features
		if features == 1 {
			rows, cols, stride = width, size, lanes
		}
		for i := range rows {
			s := src[p*features+i*stride:][:cols]
			d := tmp[i*cols:][:cols]
			if bf {
				half.WidenBF16Words(d, s)
			} else {
				half.WidenF16Words(d, s)
			}
		}
		if features == 1 {
			bf16amx.PackTransposeF32(&dst[p*width], &tmp[0], width, size, size)
		} else {
			packWidenedAMXRows(&dst[p*width], &tmp[0], width, size, width)
		}
	}
}
