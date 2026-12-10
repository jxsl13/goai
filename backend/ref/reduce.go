package ref

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Reduction reference kernels (§T7). Accumulation is always in float64 even for
// F32 inputs, narrowing only the final result — this is §V10 ACCUM, which keeps
// f32 sums from drifting with large reduction length. Attrs: "axes" []int
// (absent → reduce all), "keepdims" bool. argmax uses "axis" int (absent → flat).

// reducedShape computes the output shape and a map from input axis → output-axis
// position (-1 = omitted). reduced[ax] marks axes being reduced.
func reducedShape(in tensor.Shape, reduced []bool, keepdims bool) (tensor.Shape, []int) {
	nd := len(in)
	out := tensor.Shape{}
	outAxisOf := make([]int, nd)
	k := 0
	for ax := range nd {
		switch {
		case reduced[ax] && keepdims:
			out = append(out, 1)
			outAxisOf[ax] = k
			k++
		case reduced[ax]:
			outAxisOf[ax] = -1
		default:
			out = append(out, in[ax])
			outAxisOf[ax] = k
			k++
		}
	}
	return out, outAxisOf
}

func parseReducedMask(attrs backend.Attrs, nd int) ([]bool, error) {
	reduced := make([]bool, nd)
	pa, _ := attrs.(backend.ReduceAttrs)
	axes := pa.Axes
	if len(axes) == 0 {
		for i := range reduced {
			reduced[i] = true
		}
		return reduced, nil
	}
	for _, a := range axes {
		if a < 0 {
			a += nd
		}
		if a < 0 || a >= nd {
			return nil, fmt.Errorf("ref: reduce axis %d out of range for rank %d", a, nd)
		}
		reduced[a] = true
	}
	return reduced, nil
}

// isSum: the combine is plain float64 addition (OpSum/OpMean). The hot loops then
// inline `acc += x` instead of the per-element `combine` func-value call — which Go
// cannot inline through, so it costs a real indirect CALL on every element. Bit-exact:
// `a + x` IS what the additive combine computes, same ascending order, so §V10 f64
// accumulation is byte-identical. Max/Min/Prod keep the closure (isSum=false).
//
//perfscan:ignore PS6004 reference oracle: intentionally simple, correctness baseline not an optimization target
func reduceKernel(init float64, combine func(acc, x float64) float64, finalize func(acc float64, count int) float64, isSum bool) backend.Kernel {
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		if len(in) != 1 {
			return nil, fmt.Errorf("ref: reduce wants 1 input, got %d", len(in))
		}
		x := in[0]
		nd := x.Ndim()
		reduced, err := parseReducedMask(attrs, nd)
		if err != nil {
			return nil, err
		}
		pa, _ := attrs.(backend.ReduceAttrs)
		keepdims := pa.KeepDims
		outShape, outAxisOf := reducedShape(x.Shape(), reduced, keepdims)
		outStrides := tensor.RowMajorStrides(outShape)
		outNumel := outShape.Numel()

		acc := make([]float64, outNumel)
		for i := range acc {
			acc[i] = init
		}
		count := 1
		if outNumel > 0 {
			count = x.Numel() / outNumel // product of reduced-axis sizes
		}
		// Devirtualised traversal (§T646 follow-up): the generic loop pays a
		// per-element Unravel heap alloc + AtF64 dispatch + an O(nd) offset
		// rebuild. Here the input is exposed once as a flat row-major []float64
		// (exact widening for F32) and the output offset is carried
		// INCREMENTALLY by an odometer over per-axis effective strides
		// (eff[ax] = outStrides[outAxisOf[ax]], 0 for reduced axes — exactly the
		// coord·stride sum of the generic loop). Element order is the same
		// ascending row-major pos, so each accumulator sees the same combine
		// sequence — bit-identical.
		if xs, ok := f64Data(x); ok {
			shape := x.Shape()
			// Trailing-contiguous fast path: when the reduced axes are exactly the innermost
			// suffix (e.g. axis-1 of [rows,cols]), each output is a contiguous [count]-element
			// run, so accumulate it in a REGISTER per segment — dropping the per-element odometer
			// AND the acc[of] load/store to memory. Output index == segment (row-major over the
			// kept leading axes), and each segment sees xs[seg*count : (seg+1)*count] in the same
			// ascending order the odometer would → bit-identical combine sequence.
			trailing := count > 1
			for ax := 1; ax < nd; ax++ {
				if reduced[ax-1] && !reduced[ax] { // a kept axis after a reduced one breaks the suffix
					trailing = false
					break
				}
			}
			leading := count > 1 && !trailing
			for ax := 1; ax < nd; ax++ {
				if !reduced[ax-1] && reduced[ax] { // a reduced axis after a kept one breaks the prefix
					leading = false
					break
				}
			}
			if trailing {
				// Each output segment reduces its own contiguous xs[seg*count:(seg+1)*count] run
				// into acc[seg] — disjoint writes, same ascending combine order per segment — so
				// the segments parallelize byte-identically.
				if isSum { // inline `a += x`, no per-element indirect combine call
					parallel.Rows(outNumel, func(slo, shi int) {
						for seg := slo; seg < shi; seg++ {
							a := acc[seg]
							base := seg * count
							//perfscan:ignore PS3010 reference oracle: intentionally simple, correctness baseline not an optimization target
							for k := 0; k < count; k++ {
								a += xs[base+k]
							}
							acc[seg] = a
						}
					})
				} else {
					parallel.Rows(outNumel, func(slo, shi int) {
						for seg := slo; seg < shi; seg++ {
							a := acc[seg]
							base := seg * count
							for k := 0; k < count; k++ {
								a = combine(a, xs[base+k])
							}
							acc[seg] = a
						}
					})
				}
			} else if leading {
				// Reduced axes are the outermost prefix: for each output position of (over the kept
				// trailing axes, outNumel of them) the inputs are xs[of + r*outNumel] for r=0..count-1
				// (stride outNumel; ascending r == ascending pos), so outputs parallelize with each
				// reducing its own strided column in the SAME order the odometer would — bit-identical.
				if isSum {
					parallel.Rows(outNumel, func(olo, ohi int) {
						//perfscan:ignore PS1006 reference oracle: intentionally simple, correctness baseline not an optimization target
						for of := olo; of < ohi; of++ {
							a := acc[of]
							//perfscan:ignore PS3010 reference oracle: intentionally simple, correctness baseline not an optimization target
							for r := 0; r < count; r++ {
								//perfscan:ignore PS6011 reference oracle: intentionally simple, correctness baseline not an optimization target
								a += xs[of+r*outNumel]
							}
							acc[of] = a
						}
					})
				} else {
					parallel.Rows(outNumel, func(olo, ohi int) {
						for of := olo; of < ohi; of++ {
							a := acc[of]
							for r := 0; r < count; r++ {
								//perfscan:ignore PS6011 reference oracle: intentionally simple, correctness baseline not an optimization target
								a = combine(a, xs[of+r*outNumel])
							}
							acc[of] = a
						}
					})
				}
			} else {
				eff := make([]int, nd)
				for ax := range nd {
					if p := outAxisOf[ax]; p >= 0 && !reduced[ax] {
						eff[ax] = outStrides[p]
					}
				}
				idx := make([]int, nd)
				of := 0
				if isSum {
					//perfscan:ignore PS4005 reference oracle: intentionally simple, correctness baseline not an optimization target
					for pos := range xs {
						acc[of] += xs[pos]
						for d := nd - 1; d >= 0; d-- {
							idx[d]++
							of += eff[d]
							if idx[d] < shape[d] {
								break
							}
							idx[d] = 0
							of -= eff[d] * shape[d]
						}
					}
				} else {
					//perfscan:ignore PS4005 reference oracle: intentionally simple, correctness baseline not an optimization target
					for pos := range xs {
						acc[of] = combine(acc[of], xs[pos])
						for d := nd - 1; d >= 0; d-- {
							idx[d]++
							of += eff[d]
							if idx[d] < shape[d] {
								break
							}
							idx[d] = 0
							of -= eff[d] * shape[d]
						}
					}
				}
			}
			out := tensor.NewOn(ctx.Device(), x.Dtype(), outShape)
			os, flush, _ := outF64(out) // dtype is F32/F64 here (f64Data ok), so outF64 cannot fail
			for i := range acc {
				os[i] = finalize(acc[i], count)
			}
			flush()
			return []*tensor.Tensor{out}, nil
		}
		// Generic fallback for exotic dtypes (verbatim original loop).
		for pos := range x.Numel() {
			idx := tensor.Unravel(pos, x.Shape())
			of := 0
			for ax := range nd {
				p := outAxisOf[ax]
				if p < 0 {
					continue
				}
				coord := idx[ax]
				if reduced[ax] { // keepdims reduced axis → coord 0
					coord = 0
				}
				of += coord * outStrides[p]
			}
			acc[of] = combine(acc[of], x.AtF64(idx...))
		}

		out := tensor.NewOn(ctx.Device(), x.Dtype(), outShape)
		for i := range acc {
			out.SetF64(finalize(acc[i], count), tensor.Unravel(i, outShape)...)
		}
		return []*tensor.Tensor{out}, nil
	}
}

// argmaxKernel returns the index of the maximum along "axis" (absent → flat index
// over all elements). Ties resolve to the lowest index (numpy semantics). Output
// holds the index as a float in the input dtype (interim until int dtypes, §B12).
//
//perfscan:ignore PS6004 reference oracle: intentionally simple, correctness baseline not an optimization target
func argmaxKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("ref: argmax wants 1 input, got %d", len(in))
	}
	x := in[0]
	shape := x.Shape()
	axis := backend.ReduceAll
	if a, ok := attrs.(backend.ArgMaxAttrs); ok {
		axis = a.Axis
	}
	outShape := tensor.Shape{}
	count, stride := x.Numel(), 1
	if axis != backend.ReduceAll {
		if axis < 0 {
			axis += len(shape)
		}
		if axis < 0 || axis >= len(shape) {
			return nil, fmt.Errorf("ref: argmax axis %d out of range for rank %d", axis, len(shape))
		}
		outShape = make(tensor.Shape, 0, len(shape)-1)
		outShape = append(outShape, shape[:axis]...)
		outShape = append(outShape, shape[axis+1:]...)
		count, stride = shape[axis], shape[axis+1:].Numel()
	}
	out := tensor.NewOn(ctx.Device(), x.Dtype(), outShape)
	if count <= 1 || x.Numel() == 0 {
		return []*tensor.Tensor{out}, nil
	}
	if !x.IsContiguous() {
		x = x.Contiguous()
	}
	start, end := x.Offset(), x.Offset()+x.Numel()
	switch x.Dtype() {
	case tensor.F32:
		argmaxRows(x.Storage().F32()[start:end], out.Storage().F32(), count, stride)
	case tensor.F64:
		argmaxRows(x.Storage().F64()[start:end], out.Storage().F64(), count, stride)
	default:
		for i := range out.Numel() {
			pos := (i/stride)*count*stride + i%stride
			peak, winner := math.Inf(-1), 0
			for k := range count {
				if v := x.AtF64(tensor.Unravel(pos, shape)...); v > peak {
					peak, winner = v, k
				}
				pos += stride
			}
			out.SetF64(float64(winner), tensor.Unravel(i, outShape)...)
		}
	}
	return []*tensor.Tensor{out}, nil
}

// Each output scans one line along the reduced axis. Start at negative
// infinity so leading NaNs are skipped and all-NaN lines return zero.
func argmaxRows[T refFloat](src, dst []T, count, stride int) {
	scan := func(lo, hi int) {
		if stride == 1 {
			for i := lo; i < hi; i++ {
				peak, winner := T(math.Inf(-1)), 0
				for k, v := range src[i*count : (i+1)*count] {
					if v > peak {
						peak, winner = v, k
					}
				}
				dst[i] = T(winner)
			}
			return
		}

		// Adjacent outputs read adjacent columns of the same input row.
		// Reduce a tile together so long, strided axes still stream cache lines.
		var peaks [512]T
		for lo < hi {
			column := lo % stride
			width := min(len(peaks), stride-column, hi-lo)
			values, winners := peaks[:width], dst[lo:lo+width]
			for i := range values {
				values[i] = T(math.Inf(-1))
			}
			pos := (lo/stride)*count*stride + column
			for k := range count {
				for i, v := range src[pos : pos+width] {
					if v > values[i] {
						values[i], winners[i] = v, T(k)
					}
				}
				pos += stride
			}
			lo += width
		}
	}
	if len(src) < 4096 || len(dst) == 1 {
		scan(0, len(dst))
		return
	}
	parallel.Rows(len(dst), scan)
}

func init() {
	reg := func(op backend.Op, k backend.Kernel) {
		//perfscan:ignore PS3052 reference oracle: intentionally simple, correctness baseline not an optimization target
		std.add(op, tensor.F32, k)
		std.add(op, tensor.F64, k)
	}
	reg(backend.OpSum, reduceKernel(0, func(a, x float64) float64 { return a + x }, func(a float64, _ int) float64 { return a }, true))
	reg(backend.OpMean, reduceKernel(0, func(a, x float64) float64 { return a + x }, func(a float64, n int) float64 { return a / float64(n) }, true))
	reg(backend.OpMax, reduceKernel(math.Inf(-1), math.Max, func(a float64, _ int) float64 { return a }, false))
	reg(backend.OpMin, reduceKernel(math.Inf(1), math.Min, func(a float64, _ int) float64 { return a }, false))
	reg(backend.OpProd, reduceKernel(1, func(a, x float64) float64 { return a * x }, func(a float64, _ int) float64 { return a }, false))
	reg(backend.OpArgMax, argmaxKernel)
}
