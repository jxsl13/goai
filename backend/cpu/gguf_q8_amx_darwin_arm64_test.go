//go:build goexperiment.simd

package cpu

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestQ8AMXPromptDispatch(t *testing.T) {
	const k, n = 512, 160
	if !bf16amx.EligibleQuant(16, n, k) {
		t.Skip("requires AMX")
	}
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Sin(.014 * float64(i)))
	}
	raw, err := gguf.Quantize(w, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	input := tensor.New(tensor.F32, tensor.Shape{66, k})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = float32(math.Cos(.048 * float64(i)))
	}
	for _, rows := range []int{1, 2, 3, 4, 6, 7, 15, 16, 17, 31, 32, 33, 65} {
		x, err := input.Slice(0, 1, 1+rows)
		if err != nil {
			t.Fatal(err)
		}
		got, err := std.QMatMul(x, raw, uint32(gguf.Q8_0), n, k)
		if rows == 1 {
			if !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatalf("rows %d: %v", rows, err)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		if rows < bf16amx.MinKQuantRows {
			for i := range rows {
				row, err := x.Slice(0, i, i+1)
				if err != nil {
					t.Fatal(err)
				}
				ref, err := gguf.QMatMul(row, raw, gguf.Q8_0, n, k)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got.Storage().F32()[i*n:][:n], ref.Storage().F32()[:n]) {
					t.Fatalf("rows %d row %d: changed reduction", rows, i)
				}
			}
			continue
		}
		want, err := gguf.QMatMulF32(x, raw, gguf.Q8_0, n, k)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
			t.Fatalf("rows %d: dispatch mismatch", rows)
		}
	}
	if _, err := std.QMatMul(input, raw[:len(raw)-1], uint32(gguf.Q8_0), n, k); err == nil {
		t.Fatal("accepted truncated weight")
	}
	if _, err := std.QMatMul(input, raw, uint32(gguf.Q8_0), n-1, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatal("accepted partial column tile")
	}
}

func BenchmarkQ8AMXPrompt(b *testing.B) {
	for _, shape := range [][2]int{{512, 512}, {3072, 1024}, {1024, 3072}} {
		n, k := shape[0], shape[1]
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(math.Sin(.014 * float64(i)))
		}
		raw, err := gguf.Quantize(w, gguf.Q8_0)
		if err != nil {
			b.Fatal(err)
		}
		for _, rows := range []int{16, 32, 64, 128} {
			x := tensor.New(tensor.F32, tensor.Shape{rows, k})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(math.Cos(.048 * float64(i)))
			}
			for _, mode := range []string{"reference", "native"} {
				b.Run(fmt.Sprintf("%dx%dx%d/%s", rows, n, k, mode), func(b *testing.B) {
					project := gguf.QMatMul
					if mode == "native" {
						project = gguf.QMatMulF32
					}
					b.ReportAllocs()
					for b.Loop() {
						if _, err := project(x, raw, gguf.Q8_0, n, k); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
