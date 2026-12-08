//go:build darwin && cgo

package metal

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestRoutedQ4KSwiGLU(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const tokens, dim, hidden = 67, 256, 512
	// The transpose forces a strided source. Expert zero handles every token;
	// two others split alternating tokens across partial 32-row tiles.
	base := tensor.New(tensor.F32, tensor.Shape{dim, tokens})
	for i := range base.Storage().F32() {
		base.Storage().F32()[i] = float32(math.Sin(float64(i*7+1)) * .25)
	}
	x, err := base.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	experts := make([]backend.Q4KExpert, 3)
	makeWeight := func(n, k, seed int) ([]byte, []float32) {
		v := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range v.Storage().F32() {
			v.Storage().F32()[i] = float32(math.Sin(float64(i*seed+11)) * .06)
		}
		data, err := gguf.Quantize(v, gguf.Q4_K)
		if err != nil {
			t.Fatal(err)
		}
		w, err := (gguf.QuantTensor{GGType: uint32(gguf.Q4_K), Shape: v.Shape(), Data: data}).Dequantize()
		if err != nil {
			t.Fatal(err)
		}
		return data, w.Storage().F32()
	}
	dot := func(a, b []float32) float32 {
		var sum float64
		for i, x := range a {
			sum += float64(x) * float64(b[i])
		}
		return float32(sum)
	}
	input := x.Contiguous().Storage().F32()
	want := make([]float32, tokens*dim)
	for i := range experts {
		gb, g := makeWeight(hidden, dim, 3+2*i)
		ub, u := makeWeight(hidden, dim, 5+2*i)
		db, d := makeWeight(dim, hidden, 7+2*i)
		experts[i] = backend.Q4KExpert{Gate: gb, Up: ub, Down: db}
		for row := range tokens {
			weight := float32(.75)
			if i != 0 {
				if i != 1+row%2 {
					continue
				}
				weight = .25
			}
			experts[i].Tokens = append(experts[i].Tokens, backend.ExpertToken{Row: row, Weight: weight})
			v := input[row*dim : (row+1)*dim]
			act := make([]float32, hidden)
			for j := range act {
				a := dot(v, g[j*dim:(j+1)*dim])
				b := dot(v, u[j*dim:(j+1)*dim])
				act[j] = a / (1 + float32(math.Exp(float64(-a)))) * b
			}
			for j := range dim {
				want[row*dim+j] += weight * dot(act, d[j*hidden:(j+1)*hidden])
			}
		}
	}
	experts = append([]backend.Q4KExpert{{}}, experts...) // an idle expert needs no uploaded weights
	got, used, err := (Backend{}).RoutedQ4KSwiGLU(x, experts, hidden, 2)
	if err != nil {
		t.Fatal(err)
	}
	if !used {
		t.Skip("matrix-unit pipeline unavailable")
	}
	for i, v := range got.Storage().F32() {
		if !(math.Abs(float64(v-want[i])) <= 5e-5*math.Max(1, math.Abs(float64(want[i])))) {
			t.Fatalf("output %d = %g, want %g", i, v, want[i])
		}
	}
	experts[1].Tokens[1].Row = 0
	if _, _, err := (Backend{}).RoutedQ4KSwiGLU(x, experts, hidden, 2); err == nil {
		t.Fatal("accepted duplicate expert assignment")
	}
}
