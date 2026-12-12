package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type appendOnlyForward func(*backend.Context, []*tensor.Tensor, backend.Attrs, *tensor.Tensor) (*tensor.Tensor, error)

// NewAppendOnlyAttention prepares an FP32 attention kernel for one growing
// sequence. The existing key and value rows must stay unchanged, and each
// result owns its output.
func (b *Backend) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	if dtype != tensor.F32 {
		return nil, false
	}
	forward := newAppendOnlyForward()
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		out, err := forward(ctx, in, attrs, nil)
		if err != nil {
			return nil, err
		}
		return []*tensor.Tensor{out}, nil
	}, true
}

// NewAppendOnlyAttentionInto prepares an FP32 attention kernel for one
// growing sequence. It writes one query row into a separate CPU destination.
// Existing key and value rows must stay unchanged.
func (b *Backend) NewAppendOnlyAttentionInto(dtype tensor.Dtype) (backend.IntoKernel, bool) {
	if dtype != tensor.F32 {
		return nil, false
	}
	forward := newAppendOnlyForward()
	return func(ctx *backend.Context, in, out []*tensor.Tensor, attrs backend.Attrs) error {
		attn, _ := attrs.(backend.AttnAttrs)
		if len(in) != 3 || len(out) != 1 || out[0] == nil || in[0] == nil ||
			in[0].Ndim() != 2 || in[0].Shape()[0] != 1 || attn.Batch > 1 {
			return fmt.Errorf("cpu: append-only attention into requires one query row and one destination")
		}
		dst := out[0]
		if dst.Dtype() != tensor.F32 || dst.Device().Kind() != tensor.KindCPU ||
			!dst.Shape().Equal(in[0].Shape()) || dst.Offset() != 0 || !dst.IsContiguous() {
			return fmt.Errorf("cpu: append-only attention into requires a contiguous FP32 CPU destination matching the query")
		}
		for _, x := range in {
			if x == nil || x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU || x.Storage() == dst.Storage() {
				return fmt.Errorf("cpu: append-only attention into requires three FP32 CPU inputs separate from the destination")
			}
		}
		_, err := forward(ctx, in, attrs, dst)
		return err
	}, true
}
