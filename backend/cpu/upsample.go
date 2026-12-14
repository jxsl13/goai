package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

// upsample2dKernel resizes NCHW planes in parallel. It shares its taps and
// summation order with the reference kernel, so the results are bit-identical.
func upsample2dKernel(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("cpu: upsample2d wants 1 input, got %d", len(in))
	}
	ua, ok := attrs.(backend.UpsampleAttrs)
	if !ok {
		return nil, fmt.Errorf("cpu: upsample2d wants backend.UpsampleAttrs, got %T", attrs)
	}
	out, err := spatialpad.Upsample(in[0], ua, parallelWork)
	if err != nil {
		return nil, fmt.Errorf("cpu: %w", err)
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		std.add(backend.OpUpsample2D, dt, upsample2dKernel)
	}
}
