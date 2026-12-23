package ref

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

// gridSampleKernel is the serial reference grid_sample: bilinear, zero padding.
func gridSampleKernel(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("ref: grid_sample wants 2 inputs, got %d", len(in))
	}
	ga, ok := attrs.(backend.GridSampleAttrs)
	if !ok {
		return nil, fmt.Errorf("ref: grid_sample wants backend.GridSampleAttrs, got %T", attrs)
	}
	out, err := spatialpad.GridSample(in[0], in[1], ga, nil)
	if err != nil {
		return nil, fmt.Errorf("ref: %w", err)
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	std.add(backend.OpGridSample, tensor.F32, gridSampleKernel)
	std.add(backend.OpGridSample, tensor.F64, gridSampleKernel)
}
