package cpu

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

// Gradients for token and position tables coexist until the optimizer
// runs. Both must stay independent and use the session's allocator.
func TestGPTWorkspaceEmbeddingScatter(t *testing.T) {
	alloc := tensor.NewPool()
	b := &gptAdamWWorkspaceBackend{Backend: std, device: tensor.NewCPUDevice(alloc)}
	ctx := backend.NewContext().WithBackend(b)
	table := tensor.New(tensor.F32, tensor.Shape{4096, 2})
	ids := tensor.FromFloat32(tensor.Shape{3}, []float32{8, 5, 8})
	grad := tensor.FromFloat32(tensor.Shape{3, 2}, []float32{1, 2, 3, 4, 5, 6})
	run := func() *tensor.Tensor {
		out, err := backend.Execute(ctx, backend.OpEmbedBackward, []*tensor.Tensor{table, ids, grad}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if out[0].Device().Allocator() != alloc {
			t.Fatal("embedding scatter escaped the workspace")
		}
		return out[0]
	}
	first := run()
	ids.SetF64(5, 0)
	second := run()
	if first.AtF64(8, 0) != 6 || first.AtF64(8, 1) != 8 || second.AtF64(8, 0) != 5 || second.AtF64(5, 1) != 6 || second.AtF64(0, 0) != 0 {
		t.Fatal("duplicate rows, zero fill or independent storage changed")
	}
}
