//go:build goexperiment.simd

package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQ8GroupDispatch(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	x := tensor.New(tensor.F32, tensor.Shape{2, 32})
	w := &nn.QuantLinear{QT: gguf.Q8_0, In: 32, Out: 17, Weight: make([]byte, 34*17)}
	if _, used, err := nn.TryResidentQuantGroup(ctx, x, w, w, w); !used || err != nil {
		t.Fatalf("group=%t err=%v", used, err)
	}
	for _, other := range []*backend.Context{ctx.WithRecorder(&quantSwiGLURecorder{}), ctx.WithOpBackend(backend.OpMatMul, backend.Ref)} {
		if _, used, err := nn.TryResidentQuantGroup(other, x, w, w); used || err != nil {
			t.Fatalf("group=%t err=%v", used, err)
		}
	}
}
