//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQ5ExactProjectionMatchesDecode(t *testing.T) {
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires ARM64 CPUQ8K")
	}
	strict := active.(interface {
		QMatMulStrictBatch(*tensor.Tensor, []byte, uint32, int, int) (*tensor.Tensor, error)
	})
	const n, k = 1031, 768
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = float32(math.Sin(float64(i)*.97)) * .125
	}
	packed, err := gguf.Quantize(weights, gguf.Q5_K)
	if err != nil {
		t.Fatal(err)
	}
	const qt = uint32(gguf.Q5_K)
	input := tensor.New(tensor.F32, tensor.Shape{33, k})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Cos(float64(i) * .71))
	}
	for _, rows := range []int{1, 2, 5, 32} {
		x, err := input.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		var got *tensor.Tensor
		if rows == 1 {
			got, err = active.(backend.QuantMatMuler).QMatMul(x, packed, qt, n, k)
		} else {
			got, err = strict.QMatMulStrictBatch(x, packed, qt, n, k)
		}
		if err != nil {
			t.Fatal(err)
		}
		for i := range rows {
			row, err := x.Slice(0, i, i+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := gguf.QMatMul(row, packed, gguf.Q5_K, n, k)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32()[i*n:][:n], want.Storage().F32(),
				func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatalf("batch %d row %d changed the GGUF projection", rows, i)
			}
		}
	}
	x, err := input.Slice(0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	input.Storage().F32()[k] = float32(math.Inf(1))
	if _, err := strict.QMatMulStrictBatch(x, packed, qt, n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("strict Q5_K batch accepted nonfinite activation: %v", err)
	}
}
