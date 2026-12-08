package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleGatedDeltaState() {
	s, _ := nn.NewGatedDeltaState(2, 1)
	q, k := []float32{1, 0}, []float32{1, 0}
	out := make([]float32, 1)
	_ = s.Step(out, q, k, []float32{4}, 1, 0.5)
	fmt.Println(out)
	_ = s.Step(out, q, k, []float32{6}, 0.5, 0.5)
	fmt.Println(out)
	// Output:
	// [2]
	// [3.5]
}

func TestGatedDeltaStateAndBatchF32(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ref, _ := backend.Get(backend.Ref)
	for _, width := range []int{1, 7, 16, 32, 128, 130} {
		const steps, values = 19, 9
		input := func(n, seed int) *tensor.Tensor {
			x := tensor.New(tensor.F32, tensor.Shape{steps, n})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(math.Sin(float64(i*seed + 1)))
			}
			return x
		}
		q, k, v, alpha, beta := input(width, 3), input(width, 5), input(values, 7), input(1, 11), input(1, 13)
		for _, gate := range []*tensor.Tensor{alpha, beta} {
			for i, x := range gate.Storage().F32() {
				gate.Storage().F32()[i] = (1 + x) / 2
			}
		}
		oracle, err := nn.GatedDeltaNet(backend.NewContext().WithBackend(ref), q, k, v, alpha, beta)
		if err != nil {
			t.Fatal(err)
		}
		batch, err := nn.GatedDeltaNet(backend.NewContext().WithBackend(cpu), q, k, v, alpha, beta)
		if err != nil {
			t.Fatal(err)
		}
		s, err := nn.NewGatedDeltaState(width, values)
		if err != nil {
			t.Fatal(err)
		}
		normalized := func(x []float32) []float32 {
			y := make([]float32, len(x))
			var ss float64
			for _, a := range x {
				ss += float64(a) * float64(a)
			}
			for i, a := range x {
				y[i] = float32(float64(a) / math.Sqrt(ss+1e-12))
			}
			return y
		}
		dst := make([]float32, values)
		for pass := 0; pass < 2; pass++ {
			s.Reset()
			for i := range steps {
				if i == 5 && s.Step(dst, nil, nil, dst, 1, 1) == nil {
					t.Fatal("accepted invalid token")
				}
				query := normalized(q.Storage().F32()[i*width : (i+1)*width])
				key := normalized(k.Storage().F32()[i*width : (i+1)*width])
				if err := s.Step(dst, query, key, v.Storage().F32()[i*values:(i+1)*values], alpha.Storage().F32()[i], beta.Storage().F32()[i]); err != nil {
					t.Fatal(err)
				}
				for j, y := range dst {
					n := i*values + j
					want := oracle.Storage().F32()[n]
					if !(math.Abs(float64(y-want)) < 2e-5 && math.Abs(float64(batch.Storage().F32()[n]-want)) < 2e-5) {
						t.Fatalf("width %d token %d feature %d: stream %g batch %g reference %g", width, i, j, y, batch.Storage().F32()[n], want)
					}
				}
			}
		}
		if allocs := testing.AllocsPerRun(10, func() {
			_ = s.Step(dst, q.Storage().F32()[:width], k.Storage().F32()[:width], v.Storage().F32()[:values], 0.5, 0.5)
		}); allocs != 0 {
			t.Fatalf("step allocated %g", allocs)
		}
	}
}

func TestGatedDeltaStateDimensions(t *testing.T) {
	for _, dims := range [][2]int{{0, 1}, {1, 0}, {-1, 2}, {math.MaxInt, 2}} {
		if _, err := nn.NewGatedDeltaState(dims[0], dims[1]); err == nil {
			t.Fatalf("accepted dimensions %v", dims)
		}
	}
}
