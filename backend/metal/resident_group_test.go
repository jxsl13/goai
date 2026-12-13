//go:build darwin && cgo

package metal

import (
	"io"
	"math"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedResidentProjectionGroup(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const k = 256
	formats := []gguf.QuantType{gguf.Q4_K, gguf.Q8_0, gguf.Q6_K}
	tensors := map[string]*tensor.Tensor{}
	quants := map[string]gguf.QuantType{}
	names := []string{"key", "value", "query"}
	for i, name := range names {
		w := tensor.New(tensor.F32, tensor.Shape{512 + i*16, k})
		for j := range w.Numel() {
			w.Storage().F32()[j] = float32(math.Sin(float64(j+i) * .029))
		}
		tensors[name], quants[name] = w, formats[i]
	}
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := gguf.WriteQuantized(f, &gguf.File{Tensors: tensors}, quants); err != nil {
		t.Fatal(err)
	}
	n, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		t.Fatal(err)
	}
	page := int64(os.Getpagesize())
	if err := f.Truncate((n + page - 1) / page * page); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	b := Backend{}
	weights := make([]backend.ResidentWeight, len(names))
	for i, name := range names {
		pages, offset, ok := raw.MappedTensorPages(name)
		if !ok {
			t.Fatal("expected mapped weight pages")
		}
		w, err := b.MapQuant(pages, offset, uint32(formats[i]), tensors[name].Shape()[0], k)
		if err != nil {
			t.Fatal(err)
		}
		defer w.Close()
		weights[i] = w
	}
	for _, rows := range []int{1, 24} {
		x := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for i := range x.Numel() {
			x.Storage().F32()[i] = .125 * float32(math.Cos(float64(i)*.037))
		}
		for _, group := range [][]backend.ResidentWeight{weights[:2], weights} {
			got, used, err := b.QMatMulResidentGroup(x, group)
			if err != nil || !used {
				t.Fatalf("group not executed: used=%v err=%v", used, err)
			}
			for i, w := range group {
				want, err := w.QMatMul(x)
				if err != nil {
					t.Fatal(err)
				}
				if !got[i].Shape().Equal(want.Shape()) {
					t.Fatalf("weight %d: shape %v, want %v", i, got[i].Shape(), want.Shape())
				}
				for j, v := range want.Storage().F32() {
					delta := math.Abs(float64(v - got[i].Storage().F32()[j]))
					if math.IsNaN(delta) || delta > .015 {
						t.Fatalf("rows %d, weight %d, output %d differs by %g", rows, i, j, delta)
					}
				}
			}
		}
	}
}
