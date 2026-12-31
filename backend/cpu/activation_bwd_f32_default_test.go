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

func TestDefaultActivationTileBoundaries(t *testing.T) {
	cpu := backend.NewContext().WithBackend(cpuBackend(t))
	for _, n := range []int{1, 31, 32, 33, 127, 128, 129, 513, 131073} {
		x := tensor.New(tensor.F32, tensor.Shape{n})
		g := tensor.New(tensor.F32, tensor.Shape{n})
		for i := range n {
			x.Storage().F32()[i] = float32(i*71%239-119) / 32
			g.Storage().F32()[i] = float32(i*31%197-98) / 128
		}
		edges := []float32{0, math.Float32frombits(1 << 31), math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32, 1e-10, -1e-10, 700, -700, 701, -701, math.MaxFloat32, -math.MaxFloat32, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())}
		copy(x.Storage().F32()[max(0, n/2-3):], edges)
		for _, op := range []backend.Op{backend.OpSiLU, backend.OpSigmoid, backend.OpSoftplus, backend.OpSiLUBackward, backend.OpSoftplusBackward} {
			in := []*tensor.Tensor{x}
			if op == backend.OpSiLUBackward || op == backend.OpSoftplusBackward {
				in = append(in, g)
			}
			out, err := backend.Execute(cpu, op, in, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i, got := range out[0].Storage().F32() {
				v := float64(x.Storage().F32()[i])
				seed := float64(g.Storage().F32()[i])
				s := 1 / (1 + math.Exp(-v))
				if v < 0 {
					e := math.Exp(v)
					s = e / (1 + e)
				}
				var want float64
				switch op {
				case backend.OpSiLU:
					want = v / (1 + math.Exp(-v))
				case backend.OpSigmoid:
					want = s
				case backend.OpSoftplus:
					if v > 0 {
						want = v + math.Log1p(math.Exp(-v))
					} else {
						want = math.Log1p(math.Exp(v))
					}
				case backend.OpSiLUBackward:
					want = seed * s * (1 + v*(1-s))
				case backend.OpSoftplusBackward:
					want = seed * s
				}
				if math.Float32bits(got) != math.Float32bits(float32(want)) && !(math.IsNaN(float64(got)) && math.IsNaN(want)) {
					t.Fatalf("%v n=%d i=%d got %08x want %08x", op, n, i, math.Float32bits(got), math.Float32bits(float32(want)))
				}
			}
		}
	}
}
