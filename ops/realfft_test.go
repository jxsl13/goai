package ops_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/ops"
	"github.com/jxsl13/goai/tensor"
)

func TestRealFFTCPUParity(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dt.String(), func(t *testing.T) {
			opfixture.CheckRealFFT(t, cpu, dt, 3e-6)
		})
	}
}

func TestRealFFTValidation(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{0, 3, 5})
	y, err := ops.RFFT2(x, backend.FFTBackward)
	if err != nil || !y.Shape().Equal(tensor.Shape{0, 3, 3, 2}) {
		t.Fatalf("empty transform: %v, %v", y, err)
	}
	if _, err := ops.IRFFT2(y, 3, backend.FFTBackward); err == nil {
		t.Fatal("accepted inverse width that disagrees with packed layout")
	}
	if _, err := ops.RFFT2(x, backend.FFTNorm(3)); err == nil {
		t.Fatal("accepted unknown normalization")
	}
}

func ExampleRFFT2() {
	x := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{1, 1, 1, 1, 1, 1})
	spectrum, _ := ops.RFFT2(x, backend.FFTBackward)
	restored, _ := ops.IRFFT2(spectrum, 3, backend.FFTBackward)
	fmt.Printf("%v %.0f\n", spectrum.Shape(), spectrum.AtF64(0, 0, 0))
	fmt.Printf("%v %.0f\n", restored.Shape(), restored.AtF64(1, 2))
	// Output:
	// (2, 2, 2) 6
	// (2, 3) 1
}
