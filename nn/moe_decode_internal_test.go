package nn

import (
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Large row-major weights retain the operator route with four workers, while
// checkpoint-order weights and a sparse top-2 selection remain eligible.
func TestDecodeHostRowScheduling(t *testing.T) {
	previous := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(previous)
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	gate := tensor.New(tensor.F32, tensor.Shape{1024, 512})
	down := tensor.New(tensor.F32, tensor.Shape{512, 1024})
	expert := &SwiGLU{Wgate: gate, Wup: gate, Wdown: down}
	m := &SparseMoE{Experts: []*SwiGLU{expert, expert, expert, expert}}
	all := []int{0, 1, 2, 3}
	if m.canDecodeHostRow(ctx, all) {
		t.Fatal("large dense experts monopolized the worker pool")
	}
	if !m.canDecodeHostRow(ctx, all[:2]) {
		t.Fatal("two experts should still run on the host")
	}
	transposed, err := down.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	expert.Wgate, expert.Wup = transposed, transposed
	if !m.canDecodeHostRow(ctx, all) {
		t.Fatal("checkpoint-order weights should still run on the host")
	}
}
