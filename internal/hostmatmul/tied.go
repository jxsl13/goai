package hostmatmul

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// TiedProjection lets the active matrix kernel consume the embedding
// transpose as a view. Execute supplies a recorder-free kernel context.
func TiedProjection(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 || in[0].Ndim() != 2 || in[1].Ndim() != 2 {
		return nil, fmt.Errorf("tied projection needs a hidden matrix and an embedding matrix")
	}
	head, err := in[1].Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	return backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{in[0], head}, nil)
}
