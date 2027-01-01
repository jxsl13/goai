package nn

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Fisher and MAS differ only in the per-sample contribution. Each output
// uses the first sample's dtype, including rounding after every addition.
func gradientImportance(samples [][]*tensor.Tensor, name string, square bool) ([]*tensor.Tensor, error) {
	if len(samples) == 0 || len(samples[0]) == 0 {
		return nil, fmt.Errorf("nn: %s needs at least one sample with at least one parameter", name)
	}
	n := len(samples[0])
	for s, row := range samples {
		if len(row) != n {
			return nil, fmt.Errorf("nn: %s sample %d has %d parameters, want %d", name, s, len(row), n)
		}
	}
	total, largest := 0, 0
	for i, p := range samples[0] {
		for s, row := range samples {
			if !row[i].Shape().Equal(p.Shape()) {
				return nil, fmt.Errorf("nn: %s sample %d param %d shape %v != %v", name, s, i, row[i].Shape(), p.Shape())
			}
		}
		total += p.Numel()
		largest = max(largest, p.Numel())
	}
	out := make([]*tensor.Tensor, n)
	// Let workers allocate their own outputs when the largest parameter
	// fits in a worker share. Avoid a serial allocation pass over long lists.
	workers := parallel.Workers()
	threshold := parStepMinElems / min(len(samples), 8)
	if workers > 1 && total >= threshold && largest <= total/workers {
		parallel.Rows(n, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				p := samples[0][i]
				acc := tensor.New(p.Dtype(), p.Shape())
				importanceRange(acc, samples, i, 0, p.Numel(), square)
				out[i] = acc
			}
		})
		return out, nil
	}
	for i, p := range samples[0] {
		out[i] = tensor.New(p.Dtype(), p.Shape())
	}
	// Partition weights, not samples. A single projection can occupy all
	// workers, and uneven parameter lists share one dispatch.
	body := func(lo, hi int) {
		for i, acc := range out {
			size := acc.Numel()
			if lo < size {
				importanceRange(acc, samples, i, max(0, lo), min(size, hi), square)
			}
			lo -= size
			hi -= size
			if hi <= 0 {
				return
			}
		}
	}
	if total >= threshold {
		parallel.Rows(total, body)
	} else {
		body(0, total)
	}
	return out, nil
}

func importanceRange(acc *tensor.Tensor, samples [][]*tensor.Tensor, index, lo, hi int, square bool) {
	for _, row := range samples {
		g := row[index]
		if !g.IsContiguous() && g.Ndim() != 2 {
			for i := lo; i < hi; i++ {
				idx := tensor.Unravel(i, g.Shape())
				v := g.AtF64(idx...)
				a := acc.AtF64(idx...)
				if square {
					a += v * v
				} else {
					a += math.Abs(v)
				}
				acc.SetF64(a, idx...)
			}
		} else if g.Dtype() == tensor.F64 || acc.Dtype() == tensor.F64 {
			importanceAdd[float64](acc, g, lo, hi, square)
		} else {
			importanceAdd[float32](acc, g, lo, hi, square)
		}
	}
	if acc.Dtype() == tensor.F64 {
		importanceMean[float64](acc, lo, hi, float64(len(samples)))
	} else {
		importanceMean[float32](acc, lo, hi, float64(len(samples)))
	}
}

func importanceAdd[T float32 | float64](acc, g *tensor.Tensor, lo, hi int, square bool) {
	var tmp, buf [stepTile]T
	dense := g.IsContiguous()
	for i := lo; i < hi; {
		end := min(i+stepTile, hi)
		var x []T
		if dense {
			x = loadStepTile(g, i, end, buf[:end-i])
		} else {
			cols := g.Shape()[1]
			col := i % cols
			end = min(end, i+(cols-col))
			x = buf[:end-i]
			loadStepRow(x, g, i/cols, col)
		}
		dst := loadStepTile(acc, i, end, tmp[:end-i])
		done := importancePrefix(dst, x, square)
		if square {
			for j := done; j < len(x); j++ {
				v := x[j]
				dst[j] = T(float64(dst[j]) + float64(v)*float64(v))
			}
		} else {
			for j := done; j < len(x); j++ {
				v := x[j]
				dst[j] = T(float64(dst[j]) + math.Abs(float64(v)))
			}
		}
		storeStepTile(acc, i, end, dst)
		i = end
	}
}

func importanceMean[T float32 | float64](acc *tensor.Tensor, lo, hi int, count float64) {
	var buf [stepTile]T
	for i := lo; i < hi; i += stepTile {
		end := min(hi, i+stepTile)
		dst := loadStepTile(acc, i, end, buf[:end-i])
		for j, v := range dst {
			dst[j] = T(float64(v) / count)
		}
		storeStepTile(acc, i, end, dst)
	}
}
