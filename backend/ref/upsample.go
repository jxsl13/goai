package ref

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/spatialpad"
	"github.com/jxsl13/goai/tensor"
)

// upsample2dKernel is the serial reference resize: nearest (PyTorch
// mode="nearest") or bilinear (mode="bilinear", align_corners=False).
func upsample2dKernel(_ *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 1 {
		return nil, fmt.Errorf("ref: upsample2d wants 1 input, got %d", len(in))
	}
	ua, ok := attrs.(backend.UpsampleAttrs)
	if !ok {
		return nil, fmt.Errorf("ref: upsample2d wants backend.UpsampleAttrs, got %T", attrs)
	}
	out, err := spatialpad.Upsample(in[0], ua, nil)
	if err != nil {
		return nil, fmt.Errorf("ref: %w", err)
	}
	return []*tensor.Tensor{out}, nil
}

func init() {
	std.add(backend.OpUpsample2D, tensor.F32, upsample2dKernel)
	std.add(backend.OpUpsample2D, tensor.F64, upsample2dKernel)
}
