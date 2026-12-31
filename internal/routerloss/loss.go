// Package routerloss computes ordered host reductions for MoE load
// balancing and the standalone log-partition penalty.
package routerloss

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

var scratch = tensor.NewPool()

// Retain at most one probability tile across calls. A worker overwrites
// every entry of its own rows before foldRows sees them. Unlike tensor
// allocation this buffer needs no clearing and never escapes to a caller.
const tileSize = 1 << 19

var probabilityTile = make(chan []float64, 1)

func acquireTile(size int) []float64 {
	select {
	case buf := <-probabilityTile:
		if cap(buf) >= size {
			return buf[:size]
		}
	default:
	}
	return make([]float64, size)
}

func releaseTile(buf []float64) {
	if cap(buf) <= tileSize {
		select {
		case probabilityTile <- buf:
		default:
		}
	}
}

// Config selects the terms explicitly so a zero coefficient can retain
// the same nonfinite behavior as the separate operations.
type Config struct {
	Balance, Z     bool
	Alpha, Coeff   float64
	Loss, Gradient bool
	Seed           float64
}

// Run computes the requested scalar and/or dense logit gradient. The
// top-one assignments are constants, independent of the softmax derivative.
func (c Config) Run(x, ids *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] == 0 {
		return nil, nil, fmt.Errorf("router loss: expected a nonempty logit batch [tokens,classes]")
	}
	if c.Z && c.Coeff < 0 {
		return nil, nil, fmt.Errorf("router loss: negative z coefficient %g", c.Coeff)
	}
	rows, width := x.Shape()[0], x.Shape()[1]
	var freq []float64
	if c.Balance {
		if ids == nil || ids.Ndim() != 1 || ids.Numel() != rows {
			return nil, nil, fmt.Errorf("router loss: expected one assignment per token")
		}
		freq = make([]float64, width)
		for i := range rows {
			a := int(ids.AtF64(i))
			if a < 0 || a >= width {
				return nil, nil, fmt.Errorf("router loss: assignment %d outside [0,%d)", a, width)
			}
			freq[a]++
		}
		for j := range freq {
			freq[j] /= float64(rows)
		}
	}
	if x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64 {
		return nil, nil, fmt.Errorf("router loss: unsupported dtype %v", x.Dtype())
	}
	if width == 0 {
		// Preserve the reference logsumexp of an empty vocabulary without
		// touching storage, including zero-width views with a nonzero offset.
		var y, dx *tensor.Tensor
		if c.Loss {
			y = tensor.Full(x.Dtype(), tensor.Shape{}, c.Coeff*math.Inf(1))
		}
		if c.Gradient {
			dx = tensor.New(x.Dtype(), x.Shape())
		}
		return y, dx, nil
	}
	if x.Strides()[1] != 1 || x.Strides()[0] < width {
		x = x.Contiguous()
	}
	var y, dx *tensor.Tensor
	if c.Gradient {
		dx = tensor.New(x.Dtype(), x.Shape())
	}
	var value float64
	if x.Dtype() == tensor.F32 {
		var dst []float32
		if dx != nil {
			dst = dx.Storage().F32()
		}
		value = compute(c, x.Storage().F32()[x.Offset():], dst, freq, rows, width, x.Strides()[0], simd.ExpSumF32Exact)
	} else {
		var dst []float64
		if dx != nil {
			dst = dx.Storage().F64()
		}
		value = compute(c, x.Storage().F64()[x.Offset():], dst, freq, rows, width, x.Strides()[0], simd.ExpSumF64Exact)
	}
	if c.Loss {
		y = tensor.Full(x.Dtype(), tensor.Shape{}, value)
	}
	return y, dx, nil
}

func compute[T float32 | float64](c Config, src, dst []T, freq []float64, rows, width, stride int, sumExp func([]float64, []T, float64) float64) float64 {
	var means, zTerms []float64
	if c.Loss && c.Balance {
		means = make([]float64, width)
	}
	if c.Loss && c.Z {
		zTerms = make([]float64, rows)
	}
	scale := c.Seed * c.Alpha * float64(width) / float64(rows)
	serial := rows == 1 || rows*width < 16384 || runtime.GOMAXPROCS(0) == 1
	// Parallel balance requires a token-ordered fold into each expert.
	// Bound the temporary probability matrix to 4 MiB or one wide row.
	span := rows
	var probs []float64
	if means != nil && !serial {
		span = min(rows, max(1, tileSize/width))
		probs = acquireTile(span * width)
		defer releaseTile(probs)
	}
	// A dense FP64 gradient can hold each row's exponentials until the
	// derivative consumes them. FP32 needs unrounded FP64 probabilities.
	dst64, _ := any(dst).([]float64)
	for base := 0; base < rows; base += span {
		count := min(span, rows-base)
		work := func(lo, hi int) {
			var buf []float64
			if probs == nil && dst64 == nil && (c.Gradient || c.Balance) {
				buf = scratch.Alloc(tensor.F64, width).([]float64)
				defer scratch.Free(buf)
			}
			for local := lo; local < hi; local++ {
				i := base + local
				row := src[i*stride:][:width]
				peak := fmath.RowMax(row)
				p := buf
				if probs != nil {
					p = probs[local*width:][:width]
				} else if dst64 != nil {
					p = dst64[i*width:][:width]
				}
				sum := sumExp(p, row, peak)
				var zScale float64
				if c.Z {
					lse := peak + math.Log(sum)
					if c.Loss {
						zTerms[i] = lse * lse
					}
					zScale = c.Seed * c.Coeff * 2 * lse / float64(rows)
				}
				if !c.Balance {
					if c.Gradient {
						out := dst[i*width:][:width]
						for j, v := range p {
							out[j] = T(zScale * (v / sum))
						}
					}
					continue
				}
				var dot float64
				if c.Gradient {
					f := freq[:len(p)]
					for j, v := range p {
						prob := v / sum
						p[j] = prob
						dot += f[j] * prob
					}
				} else {
					for j, v := range p {
						p[j] = v / sum
					}
				}
				// In serial FP64 the output can alias p. Finish the loss contribution
				// before overwriting probabilities with derivatives.
				if serial && c.Loss {
					for j, v := range p {
						means[j] += v
					}
				}
				if c.Gradient {
					f := freq[:len(p)]
					out := dst[i*width:][:width]
					if c.Z {
						for j, prob := range p {
							v := T(scale * prob * (f[j] - dot))
							out[j] = v + T(zScale*prob)
						}
					} else {
						for j, prob := range p {
							out[j] = T(scale * prob * (f[j] - dot))
						}
					}
				}
			}
		}
		if serial {
			work(0, count)
		} else {
			parallel.Rows(count, work)
		}
		if probs != nil {
			foldRows(means, probs[:count*width])
		}
	}
	var value T
	if means != nil {
		var total float64
		for i, v := range means {
			total += freq[i] * (v / float64(rows))
		}
		value = T(total * (c.Alpha * float64(width)))
	}
	if zTerms != nil {
		var total float64
		for _, v := range zTerms {
			total += v
		}
		z := T(c.Coeff * total / float64(rows))
		if c.Balance {
			value += z
		} else {
			value = z
		}
	}
	return float64(value)
}

// Read and write each expert accumulator once for eight consecutive
// tokens. Left-associative additions preserve the full token order.
func foldRows(means, probs []float64) {
	n := len(means)
	if foldWide(means, probs) {
		return
	}
	for len(probs) >= 8*n {
		a, b, c, d := probs[:n], probs[n:2*n], probs[2*n:3*n], probs[3*n:4*n]
		e, f, g, h := probs[4*n:5*n], probs[5*n:6*n], probs[6*n:7*n], probs[7*n:8*n]
		for j, v := range means {
			means[j] = v + a[j] + b[j] + c[j] + d[j] + e[j] + f[j] + g[j] + h[j]
		}
		probs = probs[8*n:]
	}
	for len(probs) > 0 {
		for j, v := range probs[:n] {
			means[j] += v
		}
		probs = probs[n:]
	}
}
