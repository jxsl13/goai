package nn

import (
	"runtime"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// GradAccumulator sums the gradients of several microbatches so a large effective
// batch can be trained on limited memory (§R56). For a mean-reduction loss the
// averaged accumulation is mathematically identical to one optimizer step on the
// full concatenated batch — gradient accumulation changes only memory/compute
// scheduling, not the math (by linearity of differentiation).
//
// Usage: per microbatch compute gradients on a tape, call Add(tape.Grad); after
// the intended number of microbatches call opt.Step(acc.GradFn()) then Reset().
type GradAccumulator struct {
	params []*tensor.Tensor
	// An empty slice is logically zero. Its capacity can hold a previous
	// window's storage. Parameters with no gradients never need a buffer.
	sums  map[*tensor.Tensor][]float64
	steps int
}

// NewGradAccumulator builds an accumulator over the given parameters.
func NewGradAccumulator(params []*tensor.Tensor) *GradAccumulator {
	a := &GradAccumulator{params: params, sums: make(map[*tensor.Tensor][]float64, len(params))}
	for _, p := range params {
		a.sums[p] = nil
	}
	return a
}

// Add accumulates one microbatch's gradients (a nil gradient contributes zero).
func (a *GradAccumulator) Add(grad GradFn) {
	//perfscan:ignore PS3044 sums map lookup per param, few params, << O(Numel) accumulate
	for _, p := range a.params {
		g := grad(p)
		if g == nil {
			continue
		}
		s := a.sums[p]
		first := len(s) == 0
		if first {
			if s == nil {
				s = make([]float64, p.Numel())
			} else {
				s = s[:p.Numel()]
			}
			a.sums[p] = s
		}
		if g.Numel() == len(s) {
			if d := flatF64(g); d != nil {
				parStep(len(s), func(lo, hi int) { accumulateChunk(s[lo:hi], d[lo:hi], first) })
				continue
			}
			if d := flatF32(g); d != nil {
				parAccum(len(s), func(lo, hi int) { accumulateChunk(s[lo:hi], d[lo:hi], first) })
				continue
			}
			if d := flatHalf(g); d != nil {
				accumulateHalf(s, d, g.Dtype(), first)
				continue
			}
			if g.Ndim() == 2 && accumulateMatrix(s, g, first) {
				continue
			}
		}
		if first {
			clear(s)
		}
		idx := 0
		readGen(g, func(v float64) { s[idx] += v; idx++ })
	}
	a.steps++
}

// Steps reports how many microbatches have been accumulated since the last Reset.
func (a *GradAccumulator) Steps() int { return a.steps }

// GradFn returns a GradFn giving the AVERAGE gradient over the accumulated
// microbatches (sum ÷ Steps) — for a per-microbatch mean-reduction loss this
// equals the full-batch mean gradient. Returns nil grads before any Add.
func (a *GradAccumulator) GradFn() GradFn {
	ik := 1 / float64(a.steps)
	return func(p *tensor.Tensor) *tensor.Tensor {
		s, ok := a.sums[p]
		if !ok || a.steps == 0 {
			return nil
		}
		out := tensor.New(p.Dtype(), p.Shape())
		if len(s) == 0 {
			return out
		}
		switch out.Dtype() {
		case tensor.F64:
			d := out.Storage().F64()
			parStep(len(s), func(lo, hi int) { scaleClippedGradients(d[lo:hi], s[lo:hi], ik) })
			return out
		case tensor.F32:
			d := out.Storage().F32()
			parStep(len(s), func(lo, hi int) { accumMeanF32(d[lo:hi], s[lo:hi], ik) })
			return out
		case tensor.F16, tensor.BF16:
			d := out.Storage().U16()
			parStep(len(s), func(lo, hi int) {
				var buf [1024]float32
				for i := lo; i < hi; i += len(buf) {
					end := min(hi, i+len(buf))
					tmp := buf[:end-i]
					accumMeanF32(tmp, s[i:end], ik)
					if out.Dtype() == tensor.F16 {
						half.NarrowF16Words(d[i:end], tmp)
					} else {
						half.NarrowBF16Words(d[i:end], tmp)
					}
				}
			})
			return out
		}
		idx := 0
		//perfscan:ignore PS1002 fallback for future dtypes
		fillGen(out, func() float64 {
			v := s[idx] * ik
			idx++
			return v
		})
		return out
	}
}

// Reset discards the accumulated gradients and resets the step count.
// The next non-nil gradient overwrites each buffer on first use.
func (a *GradAccumulator) Reset() {
	for p, s := range a.sums {
		if len(s) != 0 {
			a.sums[p] = s[:0]
		}
	}
	a.steps = 0
}

func accumMeanF32(out []float32, s []float64, scale float64) {
	done := meanPrefix(out, s, scale)
	for i, v := range s[done:] {
		out[done+i] = float32(v * scale)
	}
}

func accumulateChunk[T float32 | float64](s []float64, d []T, first bool) {
	s = s[:len(d)]
	done := accumPrefix(s, d, first)
	s, d = s[done:], d[done:]
	if first {
		// Add positive zero just as a cleared buffer would, including for -0.
		for i, v := range d {
			s[i] = 0 + float64(v)
		}
		return
	}
	for i, v := range d {
		s[i] += float64(v)
	}
}

func accumulateHalf(s []float64, d []uint16, dt tensor.Dtype, first bool) {
	parAccum(len(s), func(lo, hi int) {
		lo += accumHalfPrefix(s[lo:hi], d[lo:hi], dt == tensor.BF16, first)
		if lo == hi {
			return
		}
		var buf [1024]float32
		for i := lo; i < hi; i += len(buf) {
			end := min(hi, i+len(buf))
			tmp := buf[:end-i]
			if dt == tensor.F16 {
				half.WidenF16Words(tmp, d[i:end])
			} else {
				half.WidenBF16Words(tmp, d[i:end])
			}
			accumulateChunk(s[i:end], tmp, first)
		}
	})
}

// Tile both axes so a transposed gradient reuses adjacent source
// elements without materializing a contiguous copy of the full tensor.
func accumulateMatrix(s []float64, g *tensor.Tensor, first bool) bool {
	rows, cols := g.Shape()[0], g.Shape()[1]
	rs, cs := g.Strides()[0], g.Strides()[1]
	dt := g.Dtype()
	if dt != tensor.F32 && dt != tensor.F64 && !dt.IsFloat16() {
		return false
	}
	parStepRows(rows, len(s), func(lo, hi int) {
		const r = 16
		const c = 64
		var buf [r * c]float64
		var halfBuf [r * c]float32
		for i := lo; i < hi; i += r {
			nr := min(r, hi-i)
			for j := 0; j < cols; j += c {
				nc := min(c, cols-j)
				start := g.Offset() + i*rs + j*cs
				switch dt {
				case tensor.F64:
					strided.GatherMatrix(buf[:], g.Storage().F64(), nr, nc, c, rs, cs, start)
				case tensor.F32:
					strided.GatherMatrix(buf[:], g.Storage().F32(), nr, nc, c, rs, cs, start)
				default:
					half.WidenMatrix(halfBuf[:], g.Storage().U16(), nr, nc, c, rs, cs, start, dt == tensor.BF16)
				}
				for k := range nr {
					dst := s[(i+k)*cols+j:][:nc]
					if dt.IsFloat16() {
						accumulateChunk(dst, halfBuf[k*c:][:nc], first)
					} else {
						accumulateChunk(dst, buf[k*c:][:nc], first)
					}
				}
			}
		}
	})
	return true
}

// Widening narrow gradients on ARM64 is bandwidth bound. The M2
// sweep favored fewer workers for large arrays. Partition these
// into chunks of up to 4 MiB of sums, retaining the optimizer's
// standard dispatch for smaller inputs and portable kernels.
func parAccum(n int, body func(int, int)) {
	const grain = 1 << 19
	if runtime.GOARCH != "arm64" || n <= grain || n < parStepMinElems {
		parStep(n, body)
		return
	}
	parts := (n + grain - 1) / grain
	chunk := (n + parts - 1) / parts
	parallel.Rows(parts, func(lo, hi int) { body(lo*chunk, min(n, hi*chunk)) })
}
