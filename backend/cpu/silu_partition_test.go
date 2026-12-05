package cpu

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestSiLUResultsAcrossWorkerCounts(t *testing.T) {
	if !vexpF32Fast {
		t.Skip("vector SiLU unavailable")
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	ctx := backend.NewContext().WithBackend(std)
	shape := tensor.Shape{196613}
	gate := tensor.Randn(tensor.F32, 13, shape)
	// Use a value that distinguishes the vector implementation from its
	// scalar tail on this machine, including at the internal chunk edges.
	var samples, vector [256]float32
	for i := range samples {
		samples[i] = -12 + float32(i)/11
	}
	vsiluF32(vector[:], samples[:])
	for i, v := range samples {
		if math.Float32bits(siluF32(v)) != math.Float32bits(vector[i]) {
			for j := range gate.Storage().F32() {
				gate.Storage().F32()[j] = v
			}
			break
		}
	}
	up := tensor.Randn(tensor.F32, 29, shape)
	run := func(workers int, op backend.Op, in ...*tensor.Tensor) *tensor.Tensor {
		t.Helper()
		runtime.GOMAXPROCS(workers)
		poolLastBarrierEnd.Store(0)
		out, err := backend.Execute(ctx, op, in, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out[0]
	}
	checkF32 := func(name string, a, b *tensor.Tensor) {
		t.Helper()
		x, y := a.Storage().F32(), b.Storage().F32()
		for i, v := range x {
			if math.Float32bits(v) != math.Float32bits(y[i]) {
				t.Fatalf("%s at %d: %08x != %08x", name, i, math.Float32bits(v), math.Float32bits(y[i]))
			}
		}
	}
	checkF32("SiLU", run(1, backend.OpSiLU, gate), run(5, backend.OpSiLU, gate))
	if vexpNeon {
		checkF32("SiLU backward", run(1, backend.OpSiLUBackward, gate, up), run(5, backend.OpSiLUBackward, gate, up))
	}
	fused := func(workers int) *tensor.Tensor {
		dst := gate.Cast(tensor.F32)
		runtime.GOMAXPROCS(workers)
		poolLastBarrierEnd.Store(0)
		if !std.FuseSwiGLUInPlace(dst, up) {
			t.Fatal("declined a private contiguous float32 gate")
		}
		return dst
	}
	checkF32("fused SwiGLU", fused(1), fused(5))
	if vsiluF64Fast {
		wide := gate.Cast(tensor.F64)
		a := run(1, backend.OpSiLU, wide).Storage().F64()
		b := run(5, backend.OpSiLU, wide).Storage().F64()
		for i, v := range a {
			if math.Float64bits(v) != math.Float64bits(b[i]) {
				t.Fatalf("float64 SiLU at %d: %016x != %016x", i, math.Float64bits(v), math.Float64bits(b[i]))
			}
		}
	}
}
