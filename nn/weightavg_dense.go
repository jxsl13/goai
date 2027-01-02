package nn

import (
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

type weightFold uint8

const (
	foldSnapshot weightFold = iota
	foldEMA
	foldSWA
)

// SI and EMA both start with an independent FP64 copy in logical order.
func snapshot(params []*tensor.Tensor) [][]float64 {
	out := zeroLike(params)
	for i, p := range params {
		if x := flatF64(p); x != nil {
			copy(out[i], x)
			continue
		}
		foldWeights(p, out[i], foldSnapshot, 0)
	}
	return out
}

func foldWeights(p *tensor.Tensor, avg []float64, op weightFold, rate float64) {
	if !p.IsContiguous() && p.Ndim() != 2 {
		i := 0
		readGen(p, func(w float64) {
			switch op {
			case foldEMA:
				avg[i] = float64(rate*avg[i]) + float64((1-rate)*w)
			case foldSWA:
				avg[i] += (w - avg[i]) / rate
			default:
				avg[i] = w
			}
			i++
		})
		return
	}
	if p.Dtype() == tensor.F32 && p.Ndim() == 2 && p.Strides()[0] == 1 && p.Strides()[1] >= 32 && p.Shape()[0] >= 32 && p.Shape()[1] >= 32 {
		foldTranspose(p, avg, op, rate)
		return
	}
	if p.Dtype() == tensor.F64 {
		foldTyped[float64](p, avg, op, rate)
	} else {
		foldTyped[float32](p, avg, op, rate)
	}
}

func foldTyped[T float32 | float64](p *tensor.Tensor, avg []float64, op weightFold, rate float64) {
	if len(avg) < parStepMinElems {
		foldRange[T](p, avg, 0, len(avg), op, rate)
		return
	}
	parStep(len(avg), func(lo, hi int) { foldRange[T](p, avg[lo:hi], lo, hi, op, rate) })
}

// The destination holds only the requested logical range of p.
func foldRange[T float32 | float64](p *tensor.Tensor, avg []float64, lo, hi int, op weightFold, rate float64) {
	var buf [stepTile]T
	dense := p.IsContiguous()
	for i := lo; i < hi; {
		end := min(i+stepTile, hi)
		var x []T
		if dense {
			x = loadStepTile(p, i, end, buf[:end-i])
		} else {
			cols := p.Shape()[1]
			col := i % cols
			end = min(end, i+(cols-col))
			x = buf[:end-i]
			loadStepRow(x, p, i/cols, col)
		}
		foldTile(avg[i-lo:end-lo], x, op, rate)
		i = end
	}
}

// Keep both products rounded separately for EMA. SWA divides by the
// integer snapshot count to preserve the original FP64 recurrence.
func foldTile[T float32 | float64](avg []float64, x []T, op weightFold, rate float64) {
	done := foldPrefix(avg, x, op, rate)
	avg, x = avg[done:], x[done:]
	switch op {
	case foldEMA:
		for i, v := range x {
			avg[i] = float64(rate*avg[i]) + float64((1-rate)*float64(v))
		}
	case foldSWA:
		for i, v := range x {
			avg[i] += (float64(v) - avg[i]) / rate
		}
	default:
		for i, v := range x {
			avg[i] = float64(v)
		}
	}
}

// Gather whole 32-row groups so adjacent values of tied transposed
// weights share source cache lines. Each worker owns disjoint averages.
func foldTranspose(p *tensor.Tensor, avg []float64, op weightFold, rate float64) {
	const height, width = 32, 128
	rows, cols := p.Shape()[0], p.Shape()[1]
	src, stride := p.Storage().F32(), p.Strides()[1]
	parStepRows(1+(rows-1)/height, p.Numel(), func(lo, hi int) {
		var buf [height * width]float32
		for block := lo; block < hi; block++ {
			i := block * height
			nr := min(rows-i, height)
			for j := 0; j < cols; j += width {
				nc := min(cols-j, width)
				strided.TransposeF32(buf[:], src[p.Offset()+j*stride+i:], nc, stride, 0, nr)
				for r := range nr {
					base := (i+r)*cols + j
					foldTile(avg[base:base+nc], buf[r*nc:][:nc], op, rate)
				}
			}
		}
	})
}
