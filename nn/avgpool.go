package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// AvgPool2D is the parameter-free window-mean downsampling layer over NCHW
// tensors: each Kernel×Kernel window (stepped by Stride; 0 → Kernel,
// non-overlapping) is reduced to its arithmetic mean. The sibling of MaxPool2D
// and the layer wrapper over backend.OpAvgPool2D.
//
// Reach for AvgPool2D over MaxPool2D when you want every input in the window to
// influence the output — it keeps gradients flowing to all k² taps instead of
// routing them to a single argmax, which is why it is the standard head pooling
// in ResNet-style classifiers and the downsampler in most modern conv stacks.
// Prefer MaxPool2D when the signal is a sparse "was this feature present
// anywhere" detector, where averaging dilutes the response.
//
// Pad zero-pads every spatial edge and the padding counts in the average, which is
// PyTorch's count_include_pad=True; count_include_pad=False is not supported.
// Windows that would run off the right/bottom edge are dropped (floor mode):
// out = (in + 2·Pad − Kernel)/Stride + 1, and a padded input smaller than Kernel
// is an error.
type AvgPool2D struct {
	Kernel int // pooling window size
	Stride int // window step; 0 → Kernel
	Pad    int // zero padding on every spatial edge, at most Kernel/2
}

// Forward pools x[N,C,H,W] through ctx.
func (l *AvgPool2D) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.Ndim() != 4 {
		return nil, fmt.Errorf("nn: AvgPool2D expects x rank-4 [N,C,H,W], got %v", x.Shape())
	}
	if l.Kernel <= 0 {
		return nil, fmt.Errorf("nn: AvgPool2D kernel must be > 0, got %d", l.Kernel)
	}
	if l.Stride < 0 {
		return nil, fmt.Errorf("nn: AvgPool2D stride must be >= 0 (0 → kernel), got %d", l.Stride)
	}
	//perfscan:ignore PS3038 resource-only, time flat (alloc-only)
	out, err := backend.Execute(ctx, backend.OpAvgPool2D, []*tensor.Tensor{x}, backend.PoolAttrs{Kernel: l.Kernel, Stride: l.Stride, Pad: l.Pad})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// Params returns nil — pooling has no trainable tensors.
func (l *AvgPool2D) Params() []*tensor.Tensor { return nil }
