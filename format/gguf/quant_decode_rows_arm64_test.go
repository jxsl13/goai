package gguf

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQMatMulDecodeRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(2363, 35))
	for _, qt := range []QuantType{Q4_K, Q5_K, Q6_K, Q8_0} {
		widths := []int{256, 768, 2048, 6144}
		if qt == Q8_0 {
			widths = append(widths, 32, 96, 544)
		}
		for _, k := range widths {
			const n = 37
			w := tensor.New(tensor.F32, tensor.Shape{n, k})
			for i := range w.Storage().F32() {
				w.Storage().F32()[i] = rng.Float32()*2 - 1
			}
			packed, err := Quantize(w, qt)
			if err != nil {
				t.Fatal(err)
			}
			raw := append([]byte{0}, packed...)[1:]
			src := tensor.New(tensor.F32, tensor.Shape{33, k})
			for i := range src.Storage().F32() {
				src.Storage().F32()[i] = rng.Float32()*2 - 1
			}
			for _, m := range []int{2, 3, 4, 5, 6, 7, 8, 14, 15, 31, 32} {
				x, err := src.Slice(0, 1, m+1)
				if err != nil {
					t.Fatal(err)
				}
				got, ok := QMatMulDecodeRows(x, raw, qt, n, k)
				if !ok || !slices.Equal(got.Shape(), tensor.Shape{m, n}) {
					t.Fatalf("declined %v %d %d", qt, k, m)
				}
				for r := range m {
					row, err := x.Slice(0, r, r+1)
					if err != nil {
						t.Fatal(err)
					}
					want, err := QMatMul(row, raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					for col, v := range want.Storage().F32()[:n] {
						if g := got.Storage().F32()[r*n+col]; math.Float32bits(g) != math.Float32bits(v) {
							t.Fatalf("type %v k %d m %d row %d col %d got %g want %g", qt, k, m, r, col, g, v)
						}
					}
				}
			}
		}
	}
}

func TestQMatMulDecodeRowsTileEdges(t *testing.T) {
	// Cross each edge of the two-input, two-column tile. Every input
	// and weight row differs so an accidental duplicate is observable.
	const k = 256
	for _, n := range []int{1, 2, 3} {
		raw, err := Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k)), Q4_K)
		if err != nil {
			t.Fatal(err)
		}
		x := tensor.WrapFloat32(tensor.Shape{3, k}, benchF32(3*k))
		out, ok := QMatMulDecodeRows(x, raw, Q4_K, n, k)
		if !ok {
			t.Fatalf("declined %d columns", n)
		}
		for i := range 3 {
			row, err := x.Slice(0, i, i+1)
			if err != nil {
				t.Fatal(err)
			}
			ref, err := QMatMul(row, raw, Q4_K, n, k)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(out.Storage().F32()[i*n:][:n], ref.Storage().F32()[:n]) {
				t.Fatalf("row %d differs at %d columns", i, n)
			}
		}
	}
}

func BenchmarkQMatMulDecodeRows(b *testing.B) {
	const n, k = 2048, 2048
	for _, qt := range []QuantType{Q4_K, Q5_K, Q6_K, Q8_0} {
		w := tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k))
		raw, err := Quantize(w, qt)
		if err != nil {
			b.Fatal(err)
		}
		for _, m := range []int{2, 3, 4, 6, 7, 8, 15, 32} {
			x := tensor.WrapFloat32(tensor.Shape{m, k}, benchF32(m*k))
			for _, mode := range []string{"serial", "batch"} {
				b.Run(fmt.Sprintf("%v/%d/%s", qt, m, mode), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						if mode == "batch" {
							if _, ok := QMatMulDecodeRows(x, raw, qt, n, k); !ok {
								b.Fatal("declined")
							}
							continue
						}
						for r := range m {
							row, _ := x.Slice(0, r, r+1)
							if _, err := QMatMul(row, raw, qt, n, k); err != nil {
								b.Fatal(err)
							}
						}
					}
				})
			}
		}
	}
}

func TestQMatMulDecodeRowsFallback(t *testing.T) {
	const k = 256
	raw := make([]byte, q4kBlockSize)
	x := tensor.New(tensor.F32, tensor.Shape{4, k})
	for _, tc := range []struct {
		x    *tensor.Tensor
		raw  []byte
		qt   QuantType
		n, k int
	}{
		{nil, raw, Q4_K, 1, k},
		{tensor.New(tensor.F32, tensor.Shape{1, k}), raw, Q4_K, 1, k},
		{tensor.New(tensor.F32, tensor.Shape{33, k}), raw, Q4_K, 1, k},
		{tensor.New(tensor.F64, tensor.Shape{4, k}), raw, Q4_K, 1, k},
		{x, raw[:len(raw)-1], Q4_K, 1, k},
		{x, raw, Q4_K, 2, k},
		{x, raw, Q4_K, 1, k / 2},
		{x, raw, Q8_0, 1, k},
	} {
		if y, ok := QMatMulDecodeRows(tc.x, tc.raw, tc.qt, tc.n, tc.k); ok || y != nil {
			t.Fatalf("invalid projection accepted for %d x %d", tc.n, tc.k)
		}
	}
	x.Storage().F32()[3*k+1] = float32(math.NaN())
	if y, ok := QMatMulDecodeRows(x, raw, Q4_K, 1, k); ok || y != nil {
		t.Fatal("nonfinite dot must fall back")
	}
}

func TestQ8DecodeRowsTailBounds(t *testing.T) {
	const k, n = 96, 5
	raw, err := Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k)), Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	for _, rows := range []int{2, 3, 6, 7, 10, 11, 14, 15, 30, 31} {
		storage := tensor.WrapFloat32(tensor.Shape{rows + 2, k}, benchF32((rows+2)*k))
		input, err := storage.Slice(0, 1, 1+rows)
		if err != nil {
			t.Fatal(err)
		}
		data := storage.Storage().F32()
		data[0], data[(rows+1)*k] = float32(math.NaN()), float32(math.Inf(1))
		if _, ok := QMatMulDecodeRows(input, raw, Q8_0, n, k); !ok {
			t.Fatalf("rows %d: rejected finite input view", rows)
		}
		data[(rows+1)*k-1] = float32(math.NaN())
		if y, ok := QMatMulDecodeRows(input, raw, Q8_0, n, k); ok || y != nil {
			t.Fatalf("rows %d: accepted nonfinite last row", rows)
		}
	}
}
