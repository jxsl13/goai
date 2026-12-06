//go:build q8k && q8kamx && cgo

package cpuq8k

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestAMXIntegerBatchMatchesIndividual(t *testing.T) {
	if !intelBatchAvailable() {
		t.Skip("requires usable Linux AMX INT8 tiles")
	}
	active, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires a supported Q8K backend")
	}
	p := active.(backend.ResidentQuantMatMuler)
	t.Run("full", func(t *testing.T) { checkAMXIntegerBatch(t, p, 32) })
	t.Run("partial", func(t *testing.T) { checkAMXIntegerBatch(t, p, 33) })
}

func checkAMXIntegerBatch(t *testing.T, p backend.ResidentQuantMatMuler, rows int) {
	t.Helper()
	const n, k = 64, 768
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
		implementation := resident.(*weight)
		batch := implementation.tryIntelBatch(x)
		if batch == nil {
			t.Fatal("supported matrix did not enter the AMX batch")
		}
		got, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Storage().F32(), batch.Storage().F32()) {
			t.Fatal("resident projection did not use the AMX batch")
		}
		sameBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
		for row := range rows {
			view, err := x.Slice(0, row, row+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := resident.QMatMul(view)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32()[row*n:][:n], want.Storage().F32(), sameBits) {
				t.Fatalf("format %v row %d: integer batch changed bits", qt, row)
			}
		}

		x.SetF64(math.NaN(), rows-1, k-1)
		want, err := gguf.QMatMul(x, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		fallback, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(fallback.Storage().F32(), want.Storage().F32(), sameBits) {
			t.Fatalf("format %v: nonfinite input did not use the GGUF fallback", qt)
		}
	}
}
