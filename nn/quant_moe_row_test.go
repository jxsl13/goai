package nn

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Simulate a backend handle that owns its output storage.
type reusedRowHandle struct{ scratch *tensor.Tensor }

func (h *reusedRowHandle) QMatMul(*tensor.Tensor) (*tensor.Tensor, error) { return h.scratch, nil }
func (h *reusedRowHandle) Close() error                                   { return nil }

type rowResidentBackend struct {
	backend.Backend
	handle *reusedRowHandle
}

func (b rowResidentBackend) UploadQuant([]byte, uint32, int, int) (backend.ResidentWeight, error) {
	return b.handle, nil
}

func TestQuantMoERowIgnoresForeignResidentWeights(t *testing.T) {
	old := backend.Preference()
	backend.SetPreference(backend.CPU, backend.Ref)
	t.Cleanup(func() { backend.SetPreference(old...) })
	ctx := backend.NewContext()
	x := tensor.New(tensor.F32, tensor.Shape{1, 256})
	logits := tensor.New(tensor.F32, tensor.Shape{1, 2})
	foreign := rowResidentBackend{ctx.Backend, &reusedRowHandle{x}}
	for _, field := range []string{"gate", "up", "down"} {
		t.Run(field, func(t *testing.T) {
			linear := func() *QuantLinear {
				return &QuantLinear{In: 256, Out: 256, QT: gguf.Q8_0, Weight: make([]byte, 256*8*34)}
			}
			expert := &QuantSwiGLU{Gate: linear(), Up: linear(), Down: linear()}
			switch field {
			case "gate":
				expert.Gate.prepareResident(foreign)
			case "up":
				expert.Up.prepareResident(foreign)
			case "down":
				expert.Down.prepareResident(foreign)
			}
			t.Cleanup(func() { expert.Close() })
			y, used, err := TryQuantMoERow(ctx, x, logits, []*QuantSwiGLU{expert, expert}, 2)
			if !used || err != nil || y == nil {
				t.Fatalf("bound %s: got output %v, used %v, err %v", field, y != nil, used, err)
			}
		})
	}
}

func TestQuantLinearUsesContextResidentWeight(t *testing.T) {
	ctx := backend.NewContext()
	x := tensor.New(tensor.F32, tensor.Shape{1, 256})
	a := tensor.New(tensor.F32, tensor.Shape{1, 4})
	b := tensor.New(tensor.F32, tensor.Shape{1, 4})
	linear := &QuantLinear{In: 256, Out: 4, QT: gguf.Q8_0}
	t.Cleanup(func() { linear.Close() })
	first := rowResidentBackend{ctx.Backend, &reusedRowHandle{a}}
	second := rowResidentBackend{ctx.Backend, &reusedRowHandle{b}}
	for _, provider := range []rowResidentBackend{first, second, first} {
		want := provider.handle.scratch
		got, err := linear.Forward(ctx.WithBackend(provider), x)
		if got != want || err != nil {
			t.Fatalf("got %p, want %p, err %v", got, want, err)
		}
	}
}
