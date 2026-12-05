package backend

import (
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// TryParallelMatMul projects the same short input through two or three
// checkpoint-order weights. When handled is true, the first len(weights)
// result slots hold the corresponding outputs. On error no outputs are
// returned. Recording contexts and routes to other backends use the
// caller's serial path.
func TryParallelMatMul(ctx *Context, x *tensor.Tensor, weights ...*tensor.Tensor) (out [3]*tensor.Tensor, handled bool, err error) {
	count := len(weights)
	if ctx == nil || ctx.Recorder != nil || count < 2 || count > 3 {
		return out, false, nil
	}
	capable, ok := ctx.Backend.(interface{ ParallelMatMul(rows int) bool })
	if !ok {
		return out, false, nil
	}
	if x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 || !x.IsContiguous() {
		return out, false, nil
	}
	rows, cols := x.Shape()[0], x.Shape()[1]
	if rows < 1 || rows > 8 || cols < 256 || cols > 8192 {
		return out, false, nil
	}

	if !capable.ParallelMatMul(rows) || registeredDispatchTable(ctx.Backend) == nil {
		return out, false, nil
	}
	if len(ctx.opBackends) != 0 {
		if _, observes := ctx.Backend.(RoutedKernelObserver); observes {
			return out, false, nil
		}
		active := ctx.Backend.Name()
		for _, name := range ctx.opBackends {
			if name != active {
				return out, false, nil
			}
		}
	}
	for _, w := range weights {
		if w == nil || w.Ndim() != 2 || w.Dtype() != x.Dtype() || w.Shape()[0] != cols ||
			w.Shape()[1] < 128 || w.Shape()[1] > 4096 ||
			w.Strides()[0] != 1 || w.Strides()[1] < cols ||
			w.Device().Kind() != tensor.KindCPU {
			return out, false, nil
		}
	}
	if x.Device().Kind() != tensor.KindCPU {
		return out, false, nil
	}

	var group [3]*tensor.Tensor
	copy(group[:], weights)
	var values [3]*tensor.Tensor
	var errs [3]error
	parallel.Rows(count, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			outs, err := Execute(ctx, OpMatMul, []*tensor.Tensor{x, group[i]}, nil)
			if err != nil {
				errs[i] = err
				continue
			}
			values[i] = outs[0]
		}
	})
	for _, err := range errs[:count] {
		if err != nil {
			return out, true, err
		}
	}
	return values, true, nil
}
