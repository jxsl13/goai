package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

// gridSampleKernel samples grid points in parallel. It shares its corners and
// summation order with the reference kernel, so the results are bit-identical.
func gridSampleKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("cpu: grid_sample wants 2 inputs, got %d", len(in))
	}
	ga, ok := attrs.(backend.GridSampleAttrs)
	if !ok {
		return nil, fmt.Errorf("cpu: grid_sample wants backend.GridSampleAttrs, got %T", attrs)
	}
	out, err := spatialpad.GridSample(in[0], in[1], ga, parallelWork)
	if err != nil {
		return nil, fmt.Errorf("cpu: %w", err)
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpGridSample, dt, gridSampleKernel)
	}
}
