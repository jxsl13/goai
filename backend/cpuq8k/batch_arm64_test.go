//go:build q8k && cgo && (darwin || linux)

package cpuq8k_test

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestIntegerBatchMatchesIndividual(t *testing.T) {
	if os.Getenv("GOAI_Q8K_EXPERIMENT_BATCH") != "1" {
		t.Skip("requires experimental integer batch")
	}
	const rows, n, k = 17, 132, 768
	p := uploader(t)
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(math.Sin(float64(i) * .97))
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := p.UploadQuant(raw, uint32(qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer resident.Close()
		x := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Cos(float64(i) * .71))
		}
		got, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		for row := range rows {
			view, err := x.Slice(0, row, row+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := resident.QMatMul(view)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32()[row*n:][:n], want.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatalf("format %v row %d: integer batch changed bits", qt, row)
			}
		}
	}
}
