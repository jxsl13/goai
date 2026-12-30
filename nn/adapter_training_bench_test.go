package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkAdapterTraining(b *testing.B) {
	benchAdapterTraining(b, backend.Default())
}

func benchAdapterTraining(b *testing.B, be backend.Backend) {
	const d = 1024
	w := tensor.New(tensor.F32, tensor.Shape{d, d})
	x := tensor.New(tensor.F32, tensor.Shape{16, d})
	fill := func(t *tensor.Tensor) {
		s := t.Storage().F32()
		for i := range s {
			s[i] = float32(i%127-63) / 2048
		}
	}
	fill(w)
	fill(x)
	q, err := nn.NewQLoRA(w, 64, 8, 16, 42)
	if err != nil {
		b.Fatal(err)
	}
	l, err := nn.NewLoRA(w, 8, 16, 42)
	if err != nil {
		b.Fatal(err)
	}
	dora, err := nn.NewDoRA(w, 8, 16, 42)
	if err != nil {
		b.Fatal(err)
	}
	fill(dora.A)
	fill(dora.B)
	b.Run("NewDoRA", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := nn.NewDoRA(w, 8, 16, 42); err != nil {
				b.Fatal(err)
			}
		}
	})
	fill(l.A)
	fill(l.B)
	fill(q.A)
	fill(q.B)
	b.Run("Base", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			q.Base(tensor.F32)
		}
	})
	for _, tc := range []struct {
		name    string
		forward func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error)
		params  []*tensor.Tensor
	}{
		{"DoRA", dora.Forward, dora.Params()},
		{"LoRA", l.Forward, l.Params()},
		{"QLoRA", q.Forward, q.Params()},
		{"QLoRAWithInput", q.Forward, append(q.Params(), x)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(be)
				y, err := tc.forward(tape.Context(), x)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnce(y, tc.params); err != nil {
					b.Fatal(err)
				}
				for _, p := range tc.params {
					if tape.Grad(p) == nil {
						b.Fatal("missing gradient")
					}
				}
			}
		})
	}
}
