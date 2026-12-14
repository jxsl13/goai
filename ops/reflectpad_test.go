package ops_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/ops"
	"github.com/jxsl13/goai/tensor"
)

func TestReflectPad2DCPUParity(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	for _, be := range []backend.Backend{backend.Reference(), cpu} {
		for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
			t.Run(fmt.Sprint(be.Name(), "/", dtype), func(t *testing.T) {
				opfixture.CheckReflectPad2D(t, be, dtype)
			})
		}
	}
}

func TestReflectPad2DValidation(t *testing.T) {
	input := tensor.New(tensor.F32, tensor.Shape{1, 1, 2, 3})
	for _, pad := range [][4]int{{3, 0, 0, 0}, {0, 0, 2, 0}, {0, -1, 0, 0}} {
		if _, err := ops.ReflectPad2D(input, pad[0], pad[1], pad[2], pad[3]); err == nil {
			t.Fatalf("accepted padding %v", pad)
		}
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, 1, 1, 1})
	x.Storage().F32()[0] = math.Float32frombits(0x80000000)
	y, err := ops.ReflectPad2D(x, 0, 0, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if y == x || math.Float32bits(y.Storage().F32()[0]) != 0x80000000 {
		t.Fatal("zero padding must copy without changing the value")
	}
	empty := tensor.New(tensor.F32, tensor.Shape{0, 2, 3, 4})
	y, err = ops.ReflectPad2D(empty, 1, 2, 1, 0)
	if err != nil || !y.Shape().Equal(tensor.Shape{0, 2, 4, 7}) {
		t.Fatalf("empty batch: result %v, error %v", y, err)
	}
}

func ExampleReflectPad2D() {
	x := tensor.FromFloat64(tensor.Shape{1, 1, 1, 3}, []float64{1, 2, 3})
	y, _ := ops.ReflectPad2D(x, 1, 2, 0, 0)
	fmt.Println(y.Storage().F64())
	// Output: [2 1 2 3 2 1]
}
