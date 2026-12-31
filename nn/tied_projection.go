package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// TiedProjection computes vocabulary logits [tokens,vocab] from hidden
// states [tokens,width] and the live embedding table [vocab,width].
// Pass the same table used for lookup so both contributions reach the
// same parameter. Both arguments are differentiable.
func TiedProjection(ctx *backend.Context, hidden, table *tensor.Tensor) (*tensor.Tensor, error) {
	if hidden == nil || table == nil || hidden.Ndim() != 2 || table.Ndim() != 2 || hidden.Dtype() != table.Dtype() || hidden.Shape()[1] != table.Shape()[1] {
		return nil, fmt.Errorf("nn: tied projection requires two matrices of the same dtype and width")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	_, routed := ctx.OpBackendOverride(backend.OpTiedProjection)
	if routed {
		return exec1(ctx, backend.OpTiedProjection, nil, hidden, table)
	}
	if ctx.Backend != nil && !ctx.HasOpBackendOverrides() {
		if _, ok := ctx.Backend.Kernel(backend.OpTiedProjection, hidden.Dtype()); ok {
			return exec1(ctx, backend.OpTiedProjection, nil, hidden, table)
		}
	}
	// Preserve primitive routing on devices without a native tied head.
	head, err := exec1(ctx, backend.OpTranspose, nil, table)
	if err != nil {
		return nil, err
	}
	return exec1(ctx, backend.OpMatMul, nil, hidden, head)
}
