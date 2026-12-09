package nn_test

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMoESparsePrefillMatchesDense(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F64, tensor.F32} {
		m := nn.NewSparseMoE(dt, 128, 256, 8, 2, 1)
		rng := rand.New(rand.NewPCG(3, 4))
		x := tensor.New(dt, tensor.Shape{96, 128})
		for i := 0; i < x.Numel(); i++ {
			x.SetF64(rng.NormFloat64()*0.3, tensor.Unravel(i, x.Shape())...)
		}
		sparse, _, err := m.Forward(backend.NewContext(), x) // Recorder==nil → sparse
		if err != nil {
			t.Fatal(err)
		}
		dense, _, err := m.Forward(autograd.NewTape().Context(), x) // Recorder!=nil → dense
		if err != nil {
			t.Fatal(err)
		}
		tol := 1e-12
		if dt == tensor.F32 {
			tol = 1e-5
		}
		var maxRel float64
		for i := 0; i < sparse.Numel(); i++ {
			idx := tensor.Unravel(i, sparse.Shape())
			rel := math.Abs(sparse.AtF64(idx...)-dense.AtF64(idx...)) / math.Max(1, math.Abs(dense.AtF64(idx...)))
			if rel > maxRel {
				maxRel = rel
			}
		}
		if maxRel > tol {
			t.Fatalf("%v: sparse vs dense maxRel %.3e > tol %.3e", dt, maxRel, tol)
		}
		t.Logf("%v: maxRel %.3e", dt, maxRel)
	}
}

func TestMoEHostPrefillMatchesRoutedOps(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	ops := ctx.WithOpBackend(backend.OpEmbedBackward, backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, k := range []int{0, 1, 3, 5} {
			const tokens, dim = 67, 32
			model := nn.NewSparseMoE(dt, dim, 16, 5, k, 19, nn.WithLossFreeBalance(0.02))
			reference := nn.NewSparseMoE(dt, dim, 16, 5, k, 19, nn.WithLossFreeBalance(0.02))
			base := tensor.New(dt, tensor.Shape{dim, tokens + 2})
			for i := range dim {
				for j := range tokens + 2 {
					base.SetF64(math.Sin(float64(19*i+7*j)), i, j)
				}
			}
			view, err := base.Slice(1, 1, tokens+1)
			if err != nil {
				t.Fatal(err)
			}
			x, err := view.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			if hostmoe.Select(ctx, x, len(model.Experts)) == nil || hostmoe.Select(ops, x, len(model.Experts)) != nil {
				t.Fatal("expected the CPU fast path and an operator-routed control")
			}
			got, _, err := model.Forward(ctx, x)
			if err != nil {
				t.Fatal(err)
			}
			want, _, err := reference.Forward(ops, x)
			if err != nil {
				t.Fatal(err)
			}
			if !got.Shape().Equal(want.Shape()) || got.Device() != want.Device() {
				t.Fatalf("dtype %v k %d: result layout differs", dt, k)
			}
			for i := range tokens {
				for j := range dim {
					if math.Float64bits(got.AtF64(i, j)) != math.Float64bits(want.AtF64(i, j)) {
						t.Fatalf("dtype %v k %d row %d column %d: got %g, want %g", dt, k, i, j, got.AtF64(i, j), want.AtF64(i, j))
					}
				}
			}
			if !slices.Equal(model.UpdateLoadBias(), reference.UpdateLoadBias()) {
				t.Fatalf("dtype %v k %d: load counts differ", dt, k)
			}
		}
	}
}

type wrappedMoECPU struct {
	*cpu.Backend
	fail error
}

func (b *wrappedMoECPU) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	if op == backend.OpSoftmax {
		return func(*backend.Context, []*tensor.Tensor, backend.Attrs) ([]*tensor.Tensor, error) {
			return nil, b.fail
		}, true
	}
	return b.Backend.Kernel(op, dt)
}

func TestMoEHostPrefillPreservesWrappedGate(t *testing.T) {
	be, _ := backend.Get(backend.CPU)
	wrapped := &wrappedMoECPU{Backend: be.(*cpu.Backend), fail: errors.New("custom gate")}
	model := nn.NewSparseMoE(tensor.F32, 4, 8, 3, 1, 7)
	x := tensor.New(tensor.F32, tensor.Shape{2, 4})
	if hostmoe.Select(backend.NewContext().WithBackend(&cpu.Backend{}), x, 3) != nil {
		t.Fatal("an unregistered CPU backend selected the host kernel")
	}
	_, _, err := model.Forward(backend.NewContext().WithBackend(wrapped), x)
	if !errors.Is(err, wrapped.fail) {
		t.Fatalf("got %v, want the wrapper's gate error", err)
	}
}

func TestMoEHostPrefillEmptyExperts(t *testing.T) {
	be, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(be)
	x := tensor.New(tensor.F32, tensor.Shape{2, 4})
	model := nn.NewSparseMoE(tensor.F32, 4, 8, 0, 1, 7)
	if _, _, err := model.Forward(ctx, x); err == nil {
		t.Fatal("expected softmax on an empty expert axis to fail")
	}
}

func TestMoEHostPrefillReturnsFirstExpertError(t *testing.T) {
	be, _ := backend.Get(backend.CPU)
	model := nn.NewSparseMoE(tensor.F32, 32, 16, 8, 8, 7)
	model.Experts[1], model.Experts[6] = nil, nil
	x := tensor.New(tensor.F32, tensor.Shape{64, 32})
	_, _, err := model.Forward(backend.NewContext().WithBackend(be), x)
	if err == nil || err.Error() != "nn: missing sparse expert 1" {
		t.Fatalf("got %v, want the first missing expert", err)
	}
}

func BenchmarkMoESparsePrefillManyExperts(b *testing.B) {
	const tokens, dim = 256, 128
	m := nn.NewSparseMoE(tensor.F32, dim, 256, 32, 2, 17)
	x := tensor.New(tensor.F32, tensor.Shape{tokens, dim})
	rng := rand.New(rand.NewPCG(19, 41))
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(rng.NormFloat64() * 0.3)
	}
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	b.ReportAllocs()
	for b.Loop() {
		if _, _, err := m.Forward(ctx, x); err != nil {
			b.Fatal(err)
		}
	}
}

func benchMoEFwd(b *testing.B, tks, dim, hidden, e, k int) {
	m := nn.NewSparseMoE(tensor.F64, dim, hidden, e, k, 1)
	rng := rand.New(rand.NewPCG(1, 2))
	x := tensor.New(tensor.F64, tensor.Shape{tks, dim})
	for i := 0; i < x.Numel(); i++ {
		x.SetF64(rng.NormFloat64()*0.1, tensor.Unravel(i, x.Shape())...)
	}
	ctx := backend.NewContext()
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, _, err := m.Forward(ctx, x); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMoEPrefill_512x512_e8k2(b *testing.B) { benchMoEFwd(b, 512, 512, 1024, 8, 2) }
