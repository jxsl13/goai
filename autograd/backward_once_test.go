package autograd_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestBackwardOnceRetainsRequestedGradients(t *testing.T) {
	for _, name := range []string{"plain", "hooked"} {
		t.Run(name, func(t *testing.T) {
			tape := autograd.NewTape()
			ctx := tape.Context()
			x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
			y := tensor.FromFloat64(tensor.Shape{1}, []float64{3})
			product := mustExec(t, ctx, backend.OpMul, x, y)
			segment, err := autograd.Checkpoint(tape, func(ctx *backend.Context, inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
				return backend.Execute(ctx, backend.OpMul, inputs, nil)
			}, product, y)
			if err != nil {
				t.Fatal(err)
			}
			loss := mustExec(t, ctx, backend.OpAdd, segment[0], product)
			wantX := 12.0
			if name == "hooked" {
				wantX *= 2
				tape.RegisterGradHook(x, func(grad *tensor.Tensor) *tensor.Tensor {
					if tape.Grad(segment[0]) == nil {
						t.Fatal("omitted gradient was pruned before the hook ran")
					}
					return tensor.Full(grad.Dtype(), grad.Shape(), 2*grad.AtF64(0))
				})
			}
			if err := tape.BackwardOnce(loss, []*tensor.Tensor{x, product}); err != nil {
				t.Fatal(err)
			}
			for _, entry := range []struct {
				value *tensor.Tensor
				want  float64
			}{{x, wantX}, {product, 4}} {
				if got := tape.Grad(entry.value); got == nil || got.AtF64(0) != entry.want {
					t.Fatalf("gradient = %v, want %g", got, entry.want)
				}
			}
			for _, omitted := range []*tensor.Tensor{y, segment[0], loss} {
				if tape.Grad(omitted) != nil {
					t.Fatal("unexpected gradient retained")
				}
			}
			if tape.Len() != 0 {
				t.Fatal("tape still holds consumed operations")
			}
		})
	}
}

func TestBackwardOnceTracksRepeatedTensorOutputs(t *testing.T) {
	tape := autograd.NewTape()
	ctx := tape.Context()
	x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
	y := tensor.FromFloat64(tensor.Shape{1}, []float64{3})
	product := mustExec(t, ctx, backend.OpMul, x, y)
	// A custom recorder can reuse the same tensor pointer for an output.
	// Add's VJP only needs the gradient, independent of the forward values.
	tape.Record(backend.OpAdd, []*tensor.Tensor{product, y}, []*tensor.Tensor{product}, nil)
	if err := tape.Backward(product); err != nil {
		t.Fatal(err)
	}
	want := tape.Grad(x).AtF64(0)
	if err := tape.BackwardOnce(product, []*tensor.Tensor{x}); err != nil {
		t.Fatal(err)
	}
	if got := tape.Grad(x); got == nil || got.AtF64(0) != want {
		t.Fatalf("gradient after reuse = %v, want %g", got, want)
	}
}

func TestBackwardOnceGradUsesCotangent(t *testing.T) {
	tape := autograd.NewTape()
	x := tensor.FromFloat64(tensor.Shape{2}, []float64{2, 5})
	y := tensor.FromFloat64(tensor.Shape{2}, []float64{3, 7})
	out := mustExec(t, tape.Context(), backend.OpMul, x, y)
	if err := tape.BackwardOnceGrad(out, tensor.Full(tensor.F64, tensor.Shape{1}, 2), []*tensor.Tensor{x}); err == nil {
		t.Fatal("accepted a mismatched cotangent")
	}
	cotangent := tensor.FromFloat64(tensor.Shape{2}, []float64{-2, 0.5})
	if err := tape.BackwardOnceGrad(out, cotangent, []*tensor.Tensor{x}); err != nil {
		t.Fatal(err)
	}
	g := tape.Grad(x)
	if tape.Len() != 0 || tape.Grad(y) != nil || tape.Grad(out) != nil ||
		g == nil || g.AtF64(0) != -6 || g.AtF64(1) != 3.5 {
		t.Fatalf("unexpected retained gradients: %v", g)
	}
}

type countingMatMul struct {
	backend.Backend
	calls int
}

func (b *countingMatMul) Name() backend.Name { return "countingMatMul" }

func (b *countingMatMul) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	k, ok := b.Backend.Kernel(op, dt)
	if !ok || op != backend.OpMatMul {
		return k, ok
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		b.calls++
		return k(ctx, in, attrs)
	}, true
}

func TestBackwardOnceMatMulProducts(t *testing.T) {
	x := tensor.FromFloat64(tensor.Shape{1, 2}, []float64{2, 3})
	w := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{5, 7})
	for _, tc := range []struct {
		name     string
		inputs   []*tensor.Tensor
		products int
	}{
		{"both", []*tensor.Tensor{x, w}, 2},
		{"activation", []*tensor.Tensor{x}, 1},
		{"weight", []*tensor.Tensor{w}, 1},
		{"neither", nil, 0},
		{"hook", []*tensor.Tensor{x}, 2},
		{"anomaly", []*tensor.Tensor{x}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &countingMatMul{Backend: backend.Default()}
			var opts []autograd.TapeOption
			if tc.name == "anomaly" {
				opts = append(opts, autograd.WithAnomalyDetection())
			}
			tape := autograd.NewTapeOn(b, opts...)
			fired := false
			if tc.name == "hook" {
				tape.RegisterGradHook(w, func(g *tensor.Tensor) *tensor.Tensor { fired = true; return g })
			}
			y := mustExec(t, tape.Context(), backend.OpMatMul, x, w)
			b.calls = 0
			if err := tape.BackwardOnceGrad(y, tensor.Full(tensor.F64, y.Shape(), 2), tc.inputs); err != nil {
				t.Fatal(err)
			}
			if b.calls != tc.products {
				t.Fatalf("got %d products, want %d", b.calls, tc.products)
			}
			if tc.name == "hook" && !fired {
				t.Fatal("missing hook")
			}
			for _, p := range tc.inputs {
				got := tape.Grad(p).Storage().F64()
				want := []float64{10, 14}
				if p == w {
					want = []float64{4, 6}
				}
				if got[0] != want[0] || got[1] != want[1] {
					t.Fatalf("got %v want %v", got, want)
				}
			}
		})
	}
}

func TestBackwardOnceMatMulSharedProducer(t *testing.T) {
	x := tensor.Full(tensor.F64, tensor.Shape{1, 1}, 2)
	w := tensor.Full(tensor.F64, tensor.Shape{1, 1}, 3)
	tape := autograd.NewTape()
	ctx := tape.Context()
	h := mustExec(t, ctx, backend.OpMatMul, x, w)
	y := mustExec(t, ctx, backend.OpMatMul, h, h)
	if err := tape.BackwardOnce(y, []*tensor.Tensor{x}); err != nil {
		t.Fatal(err)
	}
	if got := tape.Grad(x).AtF64(0, 0); got != 36 {
		t.Fatalf("got %g want 36", got)
	}
}

type countingEmbed struct {
	backend.Backend
	scatters int
}

func (b *countingEmbed) Name() backend.Name { return "countingEmbed" }

func (b *countingEmbed) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	k, ok := b.Backend.Kernel(op, dt)
	if !ok || op != backend.OpEmbedBackward {
		return k, ok
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		b.scatters++
		return k(ctx, in, attrs)
	}, true
}

func TestBackwardOnceFrozenPrefix(t *testing.T) {
	table := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 2, 3, 4, 5, 6})
	ids := tensor.FromFloat64(tensor.Shape{3}, []float64{2, 0, 2})
	bias := tensor.Ones(tensor.F64, table.Shape())
	w := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{2, 3})
	for _, tc := range []struct {
		name     string
		params   []*tensor.Tensor
		scatters int
	}{
		{"frozen", []*tensor.Tensor{w}, 0},
		{"indices", []*tensor.Tensor{w, ids}, 0},
		{"trainable table", []*tensor.Tensor{w, table}, 1},
		{"trainable ancestor", []*tensor.Tensor{bias}, 1},
		{"hook", []*tensor.Tensor{w}, 1},
		{"anomaly", []*tensor.Tensor{w}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := &countingEmbed{Backend: backend.Reference()}
			var opts []autograd.TapeOption
			if tc.name == "anomaly" {
				opts = append(opts, autograd.WithAnomalyDetection())
			}
			tape := autograd.NewTapeOn(b, opts...)
			fired := false
			if tc.name == "hook" {
				tape.RegisterGradHook(table, func(g *tensor.Tensor) *tensor.Tensor { fired = true; return g })
			}
			ctx := tape.Context()
			h := mustExec(t, ctx, backend.OpAdd, table, bias)
			x := mustExec(t, ctx, backend.OpEmbed, h, ids)
			y := mustExec(t, ctx, backend.OpMatMul, x, w)
			if err := tape.BackwardOnce(y, tc.params); err != nil {
				t.Fatal(err)
			}
			if b.scatters != tc.scatters {
				t.Fatalf("got %d scatters, want %d", b.scatters, tc.scatters)
			}
			if tc.name == "hook" && !fired {
				t.Fatal("missing table gradient hook")
			}
			if tape.Grad(ids) != nil {
				t.Fatal("indices should be non-differentiable")
			}
			for _, p := range tc.params {
				if p == ids {
					continue
				}
				want := []float64{2, 3, 0, 0, 4, 6}
				if p == w {
					want = []float64{14, 17}
				}
				if got := tape.Grad(p); got == nil || !slices.Equal(got.Storage().F64(), want) {
					t.Fatalf("gradient %v, want %v", got, want)
				}
			}
		})
	}
}

type countingProduct struct {
	backend.Backend
	calls int
}

func (b *countingProduct) Name() backend.Name { return "countingProduct" }
func (b *countingProduct) Kernel(op backend.Op, dt tensor.Dtype) (backend.Kernel, bool) {
	k, ok := b.Backend.Kernel(op, dt)
	if !ok || op != backend.OpMul {
		return k, ok
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		b.calls++
		return k(ctx, in, attrs)
	}, true
}

func TestBackwardOnceProducts(t *testing.T) {
	a := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{1, 2, 3, 4})
	b := tensor.FromFloat64(tensor.Shape{2}, []float64{5, 7})
	for _, tc := range []struct {
		name   string
		inputs []*tensor.Tensor
		calls  int
	}{
		{"activation", []*tensor.Tensor{a}, 1}, {"scale", []*tensor.Tensor{b}, 1},
		{"both", []*tensor.Tensor{a, b}, 2}, {"neither", nil, 0},
		{"hook", []*tensor.Tensor{a}, 2}, {"anomaly", []*tensor.Tensor{a}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			counter := &countingProduct{Backend: backend.Default()}
			var opts []autograd.TapeOption
			if tc.name == "anomaly" {
				opts = append(opts, autograd.WithAnomalyDetection())
			}
			tape := autograd.NewTapeOn(counter, opts...)
			fired := false
			if tc.name == "hook" {
				tape.RegisterGradHook(b, func(g *tensor.Tensor) *tensor.Tensor { fired = true; return g })
			}
			y := mustExec(t, tape.Context(), backend.OpMul, a, b)
			counter.calls = 0
			seed := tensor.FromFloat64(a.Shape(), []float64{1, -2, 3, -4})
			if err := tape.BackwardOnceGrad(y, seed, tc.inputs); err != nil {
				t.Fatal(err)
			}
			if counter.calls != tc.calls || fired != (tc.name == "hook") {
				t.Fatalf("calls=%d hook=%v", counter.calls, fired)
			}
			for _, p := range tc.inputs {
				want := []float64{5, -14, 15, -28}
				if p == b {
					want = []float64{10, -20}
				}
				if !slices.Equal(tape.Grad(p).Storage().F64(), want) {
					t.Fatalf("wrong gradient for %v", p.Shape())
				}
			}
		})
	}
	// A shared producer still receives both contributions.
	tape := autograd.NewTape()
	y := mustExec(t, tape.Context(), backend.OpMul, a, b)
	z := mustExec(t, tape.Context(), backend.OpMul, y, y)
	if err := tape.BackwardOnce(z, []*tensor.Tensor{b}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tape.Grad(b).Storage().F64(), []float64{100, 280}) {
		t.Fatal("lost shared ancestor contribution")
	}
}

// A wrapper may add observable behavior even when its arithmetic is
// identical to the CPU backend. Preserve its kernel dispatch.
func TestBackwardOnceWrappedChannelProduct(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	b := &countingProduct{Backend: cpu}
	tape := autograd.NewTapeOn(b)
	x := tensor.Full(tensor.F32, tensor.Shape{257, 32}, .5)
	scale := tensor.Ones(tensor.F32, tensor.Shape{32})
	y := mustExec(t, tape.Context(), backend.OpMul, scale, x)
	b.calls = 0
	if err := tape.BackwardOnceGrad(y, tensor.Full(tensor.F32, y.Shape(), .25), []*tensor.Tensor{scale}); err != nil {
		t.Fatal(err)
	}
	if b.calls != 1 || tape.Grad(scale).AtF64(0) != 257*.125 {
		t.Fatalf("calls=%d gradient=%v", b.calls, tape.Grad(scale))
	}
}
