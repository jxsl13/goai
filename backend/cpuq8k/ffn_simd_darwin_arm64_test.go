//go:build cgo && goexperiment.simd

package cpuq8k

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestStrictSIMDActivation(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	p := groupedProvider{&provider{fuser: cpu.(backend.SwiGLUInPlaceFuser)}}
	for _, rows := range []int{2, 3, 7, 31, 32} {
		for _, width := range []int{4, 260, 6144} {
			gate := tensor.New(tensor.F32, tensor.Shape{rows, width})
			up := tensor.New(tensor.F32, gate.Shape())
			g, u := gate.Storage().F32(), up.Storage().F32()
			for i := range g {
				g[i] = float32(12 * math.Sin(float64(i)*.27))
				u[i] = float32(math.Cos(float64(i) * .33))
			}
			want, original := slices.Clone(g), slices.Clone(u)
			for i := range rows {
				a := tensor.WrapFloat32(tensor.Shape{1, width}, want[i*width:][:width:width])
				b := tensor.WrapFloat32(tensor.Shape{1, width}, original[i*width:][:width:width])
				if !p.FuseSwiGLUInPlace(a, b) {
					t.Fatal("single-row activation declined")
				}
			}
			if !p.FuseSwiGLUStrictBatch(gate, up) {
				t.Fatalf("declined %d x %d", rows, width)
			}
			if !slices.EqualFunc(want, g, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) || !slices.Equal(original, u) {
				t.Fatalf("activation changed at %d x %d", rows, width)
			}
		}
	}
	x := tensor.New(tensor.F32, tensor.Shape{3, 256})
	y := tensor.New(tensor.F32, x.Shape())
	tail := tensor.New(tensor.F32, tensor.Shape{3, 255})
	prefix, _ := x.Slice(0, 0, 2)
	prefixUp, _ := y.Slice(0, 0, 2)
	if p.FuseSwiGLUStrictBatch(x, x) || p.FuseSwiGLUStrictBatch(nil, y) || p.FuseSwiGLUStrictBatch(prefix, prefixUp) || p.FuseSwiGLUStrictBatch(tail, tensor.New(tensor.F32, tail.Shape())) {
		t.Fatal("accepted invalid activation")
	}
	x.Storage().F32()[256] = float32(math.NaN())
	if p.FuseSwiGLUStrictBatch(x, y) {
		t.Fatal("accepted nonfinite activation")
	}
}

func TestStrictSIMDFFN(t *testing.T) {
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok || !i8mmBatchAvailable {
		t.Skip("requires CPUQ8K with I8MM")
	}
	if _, ok := b.(*groupedProvider); !ok {
		t.Skip("requires grouped projections")
	}
	if runtime.GOMAXPROCS(0) < 2 {
		old := runtime.GOMAXPROCS(2)
		t.Cleanup(func() { runtime.GOMAXPROCS(old) })
	}
	ctx := backend.NewContext().WithBackend(b)
	makeLinear := func(n, k int, qt gguf.QuantType, seed float64) *nn.QuantLinear {
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(.05 * math.Sin(float64(i)*.21+seed))
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		layer := &nn.QuantLinear{In: k, Out: n, Weight: raw, QT: qt}
		t.Cleanup(func() {
			if err := layer.Close(); err != nil {
				t.Error(err)
			}
		})
		return layer
	}
	const dim, hidden = 512, 1024
	ffn := nn.QuantSwiGLU{Gate: makeLinear(hidden, dim, gguf.Q4_K, .2), Up: makeLinear(hidden, dim, gguf.Q4_K, .7), Down: makeLinear(dim, hidden, gguf.Q6_K, .3)}
	work := nn.NewStrictBatchProjectionWorkspace()
	for _, rows := range []int{2, 3, 4, 15, 32} {
		x := tensor.New(tensor.F32, tensor.Shape{rows, dim})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Cos(float64(i) * .17))
		}
		out, err := ffn.ForwardWithWorkspace(ctx, x, work)
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			row, err := x.Slice(0, i, i+1)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := ffn.Forward(ctx, row)
			if err != nil {
				t.Fatal(err)
			}
			for j, v := range ref.Storage().F32()[:dim] {
				if math.Float32bits(v) != math.Float32bits(out.Storage().F32()[i*dim+j]) {
					t.Fatalf("rows %d row %d output %d changed", rows, i, j)
				}
			}
		}
	}
}
