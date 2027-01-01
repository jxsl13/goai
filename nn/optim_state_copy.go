package nn

import (
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

func restoreStateBuffer(dst []float64, src *tensor.Tensor) {
	if src.IsContiguous() {
		captureDenseState(src, dst)
		return
	}
	if src.Ndim() == 2 {
		rows, cols := src.Shape()[0], src.Shape()[1]
		rs, cs := src.Strides()[0], src.Strides()[1]
		parStepRows(rows, len(dst), func(lo, hi int) {
			off := src.Offset() + lo*rs
			d := dst[lo*cols : hi*cols]
			switch src.Dtype() {
			case tensor.F64:
				strided.GatherMatrix(d, src.Storage().F64(), hi-lo, cols, cols, rs, cs, off)
			case tensor.F32:
				strided.GatherMatrix(d, src.Storage().F32(), hi-lo, cols, cols, rs, cs, off)
			default:
				for row := lo; row < hi; row++ {
					for col := 0; col < cols; col += stepTile {
						loadStepRow(dst[row*cols+col:row*cols+min(col+stepTile, cols)], src, row, col)
					}
				}
			}
		})
		return
	}
	for j := range dst {
		dst[j] = src.AtF64(tensor.Unravel(j, src.Shape())...)
	}
}

// captureDenseState copies contiguous weights or checkpoint data into
// a private FP64 buffer. Each worker widens at most one tile at a time.
func captureDenseState(src *tensor.Tensor, dst []float64) {
	if len(dst) < parStepMinElems {
		captureStateRange(src, dst, 0, len(dst))
		return
	}
	parStep(len(dst), func(lo, hi int) { captureStateRange(src, dst, lo, hi) })
}

func captureStateRange(src *tensor.Tensor, dst []float64, lo, hi int) {
	if f := flatF64(src); f != nil {
		copy(dst[lo:hi], f[lo:hi])
		return
	}
	if f := flatF32(src); f != nil {
		widenState(dst[lo:hi], f[lo:hi])
		return
	}
	var buf [stepTile]float32
	for start := lo; start < hi; start += stepTile {
		end := min(hi, start+stepTile)
		widenState(dst[start:end], loadStepTile(src, start, end, buf[:end-start]))
	}
}

func widenState(dst []float64, src []float32) {
	for i := lookaheadCapturePrefix(src, dst); i < len(src); i++ {
		dst[i] = float64(src[i])
	}
}
