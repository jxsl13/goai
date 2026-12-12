//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestAddIntoAliasesResidual(t *testing.T) {
	be, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("CPUQ8K is unavailable on this host")
	}
	into, ok := be.(backend.IntoBackend)
	if !ok {
		t.Fatal("CPUQ8K lacks destination kernels")
	}
	if _, ok := into.IntoKernel(backend.OpAdd, tensor.F32); !ok {
		t.Fatal("CPUQ8K lacks a native F32 add destination kernel")
	}
	ctx := backend.NewContext().WithBackend(be)
	residual, update := make([]float32, 32), make([]float32, 32)
	for i := range residual {
		residual[i], update[i] = float32(i)/7, float32(11-i)/3
	}
	residual[0] = math.Float32frombits(0x7fc00023)
	update[0] = math.Float32frombits(0x7fc00047)
	residual[1], update[1] = math.Float32frombits(0x80000000), math.Float32frombits(0x80000000)
	shape := tensor.Shape{1, len(residual)}
	x, delta := tensor.FromFloat32(shape, residual), tensor.FromFloat32(shape, update)
	in := []*tensor.Tensor{x, delta}
	want, err := backend.Execute(ctx, backend.OpAdd, in, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := backend.ExecuteInto(ctx, backend.OpAdd, in, []*tensor.Tensor{x}, nil); err != nil {
		t.Fatal(err)
	}
	for i, v := range x.Storage().F32() {
		if got, expected := math.Float32bits(v), math.Float32bits(want[0].Storage().F32()[i]); got != expected {
			t.Fatalf("residual element %d = %08x, want %08x", i, got, expected)
		}
		if math.Float32bits(delta.Storage().F32()[i]) != math.Float32bits(update[i]) {
			t.Fatalf("update element %d was mutated", i)
		}
	}
}
