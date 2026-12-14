package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Upsample2D is the parameter-free resize layer over NCHW tensors: it scales
// both spatial axes by the integer Scale, like PyTorch's
// nn.Upsample(scale_factor=Scale). Mode is backend.UpsampleNearest (the zero
// value, the U-Net and FPN decoder default) or backend.UpsampleBilinear
// (align_corners=False).
type Upsample2D struct {
	// Scale multiplies both spatial sizes; it must be at least 1.
	Scale int
	// Mode is the interpolation; the zero value is backend.UpsampleNearest.
	Mode backend.UpsampleMode
}

// Forward resizes x[N,C,H,W] to [N,C,H·Scale,W·Scale] through ctx.
func (l *Upsample2D) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Ndim() != 4 {
		return nil, fmt.Errorf("nn: Upsample2D expects x rank-4 [N,C,H,W], got %v", x.Shape())
	}
	if l.Scale < 1 {
		return nil, fmt.Errorf("nn: Upsample2D scale must be ≥ 1, got %d", l.Scale)
	}
	out, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{x},
		backend.UpsampleAttrs{OutH: x.Shape()[2] * l.Scale, OutW: x.Shape()[3] * l.Scale, Mode: l.Mode})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// Params returns nil — resizing has no trainable tensors.
func (l *Upsample2D) Params() []*tensor.Tensor { return nil }
