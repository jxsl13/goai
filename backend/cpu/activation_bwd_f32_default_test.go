//go:build !((arm64 || amd64) && goexperiment.simd)

package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestDefaultF32ActivationGradientsExact(t *testing.T) {
	cpu := cpuBackend(t)
	ref := backend.Reference()
	x := tensor.New(tensor.F32, tensor.Shape{257, 289})
	grad := tensor.New(tensor.F32, tensor.Shape{257, 289})
	xs, gs := x.Storage().F32(), grad.Storage().F32()
	for i := range xs {
		xs[i] = float32((i*71)%257-128) / 17
		gs[i] = float32((i*17)%123-61) / 31
	}
	edges := []float32{
		0, math.Float32frombits(0x80000000), math.SmallestNonzeroFloat32,
		math.MaxFloat32, -math.MaxFloat32, float32(math.Inf(1)),
		float32(math.Inf(-1)), math.Float32frombits(0x7fc00042), -100, 100,
	}
	copy(xs, edges)
	copy(gs[len(edges):], edges)
	view, err := x.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	upstream, err := grad.Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range []backend.Op{backend.OpGELUBackward, backend.OpSiLUBackward, backend.OpSoftplusBackward} {
		t.Run(op.String(), func(t *testing.T) {
			if _, ok := cpu.Kernel(op, tensor.F32); !ok {
				t.Fatal("CPU float32 derivative is unregistered")
			}
			inputs := []*tensor.Tensor{view, upstream}
			got, err := backend.Execute(backend.NewContext().WithBackend(cpu), op, inputs, nil)
			if err != nil {
				t.Fatal(err)
			}
			want, err := backend.Execute(backend.NewContext().WithBackend(ref), op, inputs, nil)
			if err != nil {
				t.Fatal(err)
			}
			a, b := got[0].Storage().F32(), want[0].Storage().F32()
			for i, value := range a {
				if math.Float32bits(value) != math.Float32bits(b[i]) &&
					!(math.IsNaN(float64(value)) && math.IsNaN(float64(b[i]))) {
					t.Fatalf("gradient at %d = %08x, want %08x", i, math.Float32bits(value), math.Float32bits(b[i]))
				}
			}
		})
	}
}
