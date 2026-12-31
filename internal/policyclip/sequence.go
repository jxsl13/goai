package policyclip

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Sequence evaluates the GSPO objective, its policy gradient, or both.
// Each response owns one ordered log ratio and one gradient value shared
// by all its tokens. A detached loss and gradient need only one ratio pass.
func Sequence(in []*tensor.Tensor, lengths []int, eps, seed float64, loss, gradient bool) (*tensor.Tensor, *tensor.Tensor, error) {
	if len(in) != 3 || len(lengths) == 0 || in[0] == nil || in[1] == nil || in[2] == nil {
		return nil, nil, fmt.Errorf("gspo: expected policy, rollout, advantages and lengths")
	}
	x, old, adv := in[0], in[1], in[2]
	if x.Ndim() != 1 || !old.Shape().Equal(x.Shape()) || adv.Ndim() != 1 || adv.Numel() != len(lengths) {
		return nil, nil, fmt.Errorf("gspo: expected matching flat policies and one advantage per response")
	}
	n := x.Numel()
	off := 0
	for i, l := range lengths {
		if l <= 0 || l > n-off {
			return nil, nil, fmt.Errorf("gspo: invalid length[%d] = %d for %d remaining tokens", i, l, n-off)
		}
		off += l
	}
	if off != n {
		return nil, nil, fmt.Errorf("gspo: lengths cover %d of %d tokens", off, n)
	}
	var y, dx *tensor.Tensor
	if gradient {
		dx = tensor.New(x.Dtype(), x.Shape())
	}
	var total float64
	switch x.Dtype() {
	case tensor.F32:
		total = sequences[float32](x, old, adv, dx, lengths, eps, seed, loss)
	case tensor.F64:
		total = sequences[float64](x, old, adv, dx, lengths, eps, seed, loss)
	default:
		return nil, nil, fmt.Errorf("gspo: unsupported policy dtype %v", x.Dtype())
	}
	if loss {
		y = tensor.Full(x.Dtype(), tensor.Shape{}, -total/float64(len(lengths)))
	}
	return y, dx, nil
}

func sequences[T float32 | float64](x, old, adv, dx *tensor.Tensor, lengths []int, eps, seed float64, loss bool) float64 {
	current := data[T](x)
	var frozen, out []T
	if old.Dtype() == x.Dtype() {
		frozen = data[T](old)
	}
	if dx != nil {
		out = data[T](dx)
	}
	m := len(lengths)
	scale := seed / float64(m)
	lo, hi := 1-eps, 1+eps
	var terms []float64
	work := func(first, last, off int) float64 {
		var total float64
		var sums [4]float64
		for i := first; i < last; i++ {
			l := lengths[i]
			end := off + l
			lane := (i - first) % 4
			var delta float64
			if frozen != nil && i-lane+4 <= last {
				if lane == 0 {
					sums = groupDeltas(current[off:], frozen[off:], lengths[i:i+4])
				}
				delta = sums[lane]
			} else if frozen != nil {
				row, prev := current[off:end], frozen[off:end]
				for j, v := range row {
					delta += float64(v) - float64(prev[j])
				}
			} else {
				for j := off; j < end; j++ {
					delta += float64(current[j]) - old.AtF64(j)
				}
			}
			r := math.Exp(delta / float64(l))
			a := adv.AtF64(i)
			clipped := fmath.Max(lo, fmath.Min(hi, r)) * a
			if loss {
				value := fmath.Min(r*a, clipped)
				if terms == nil {
					total += value
				} else {
					terms[i] = value
				}
			}
			if out != nil {
				var ds float64
				if r*a <= clipped || r > lo && r < hi {
					ds = a * r
				}
				per := T(scale * -ds / float64(l))
				dst := out[off:end]
				for len(dst) >= 8 {
					block := (*[8]T)(dst)
					*block = [8]T{per, per, per, per, per, per, per, per}
					dst = dst[8:]
				}
				for j := range dst {
					dst[j] = per
				}
			}
			off = end
		}
		return total
	}
	if len(current) < 32768 || m == 1 || runtime.GOMAXPROCS(0) == 1 {
		return work(0, m, 0)
	}
	// Target even token counts, reserving a response for each worker.
	// Never split a response or reassociate its token sum.
	parts := min(m, parallel.Workers(), runtime.GOMAXPROCS(0))
	type boundary struct{ seq, token int }
	cuts := make([]boundary, parts+1)
	stride := 1 + (len(current)-1)/parts
	i, off := 0, 0
	for j := 1; j < parts; j++ {
		for i == cuts[j-1].seq || (off < j*stride && i < m-(parts-j)) {
			off += lengths[i]
			i++
		}
		cuts[j] = boundary{i, off}
	}
	cuts[parts] = boundary{m, len(current)}
	if loss {
		terms = scratch.Alloc(tensor.F64, m).([]float64)
		defer scratch.Free(terms)
	}
	parallel.Rows(parts, func(start, end int) { work(cuts[start].seq, cuts[end].seq, cuts[start].token) })
	var total float64
	for _, v := range terms {
		total += v
	}
	return total
}

// Sum four independent responses together to expose instruction-level
// parallelism while preserving the original addition order in each.
func groupDeltas[T float32 | float64](x, y []T, lengths []int) [4]float64 {
	a, b, c, d := lengths[0], lengths[1], lengths[2], lengths[3]
	n := min(a, b, c, d)
	var sa, sb, sc, sd float64
	for i := range n {
		sa += float64(x[i]) - float64(y[i])
		sb += float64(x[a+i]) - float64(y[a+i])
		sc += float64(x[a+b+i]) - float64(y[a+b+i])
		sd += float64(x[a+b+c+i]) - float64(y[a+b+c+i])
	}
	sums := [4]float64{sa, sb, sc, sd}
	if a == b && b == c && c == d {
		return sums
	}
	off := 0
	for lane, size := range lengths {
		sum := sums[lane]
		row, prev := x[off+n:off+size], y[off+n:off+size]
		for j, v := range row {
			sum += float64(v) - float64(prev[j])
		}
		sums[lane] = sum
		off += size
	}
	return sums
}
