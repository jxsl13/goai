//go:build goexperiment.simd

package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func q8GroupWeights(t testing.TB, k int, widths ...int) []QuantTensor {
	t.Helper()
	weights := make([]QuantTensor, len(widths))
	for i, n := range widths {
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for j := range w.Storage().F32() {
			w.Storage().F32()[j] = float32(math.Sin(.07*float64(j) + float64(i)))
		}
		raw, err := Quantize(w, Q8_0)
		if err != nil {
			t.Fatal(err)
		}
		weights[i] = QuantTensor{GGType: uint32(Q8_0), Shape: w.Shape(), Data: raw}
	}
	return weights
}

func TestQ8GroupRows(t *testing.T) {
	for _, k := range []int{32, 512, 1024} {
		weights := q8GroupWeights(t, k, 1025, 127, 263)
		for _, m := range []int{1, 2, 3, 4, 5, 7, 8, 15} {
			input := tensor.WrapFloat32(tensor.Shape{m + 1, k}, benchF32((m+1)*k))
			x, err := input.Slice(0, 1, m+1)
			if err != nil {
				t.Fatal(err)
			}
			for count := 2; count <= 3; count++ {
				got, ok := QMatMulF32Group(x, weights[:count])
				if !ok {
					t.Fatalf("declined %d rows k=%d", m, k)
				}
				dst := make([][]float32, count)
				for i, w := range weights[:count] {
					dst[i] = make([]float32, m*w.Shape[0])
				}
				if !QMatMulF32GroupInto(dst, x, weights[:count]) {
					t.Fatal("declined valid output")
				}
				for i, w := range weights[:count] {
					n := w.Shape[0]
					if !got[i].Shape().Equal(tensor.Shape{m, n}) || !slices.Equal(dst[i], got[i].Storage().F32()) {
						t.Fatalf("destination mismatch on matrix %d", i)
					}
					for r := range m {
						row, err := x.Slice(0, r, r+1)
						if err != nil {
							t.Fatal(err)
						}
						want, err := QMatMul(row, w.Data, Q8_0, n, k)
						if err != nil {
							t.Fatal(err)
						}
						for j, v := range want.Storage().F32()[:n] {
							if math.Float32bits(dst[i][r*n+j]) != math.Float32bits(v) {
								t.Fatalf("k=%d m=%d matrix=%d row=%d column=%d", k, m, i, r, j)
							}
						}
					}
				}
			}
		}
	}
}

func TestQ8GroupFallback(t *testing.T) {
	const k = 32
	ws := q8GroupWeights(t, k, 16, 16)
	x := tensor.WrapFloat32(tensor.Shape{1, k}, benchF32(k))
	a, b := make([]float32, 16), make([]float32, 16)
	for _, dst := range [][][]float32{{a, b[1:]}, {a, a}, {a, x.Storage().F32()[2:18]}} {
		if QMatMulF32GroupInto(dst, x, ws) {
			t.Fatal("accepted short or overlapping output")
		}
	}
	if !QMatMulF32GroupInto([][]float32{a}, x, ws[:1]) {
		t.Fatal("single destination rejected")
	}
	for _, bad := range []QuantTensor{{GGType: uint32(Q4_K), Shape: ws[1].Shape, Data: ws[1].Data}, {GGType: uint32(Q8_0), Shape: tensor.Shape{16}, Data: ws[1].Data}, {GGType: uint32(Q8_0), Shape: ws[1].Shape, Data: ws[1].Data[1:]}} {
		if _, ok := QMatMulF32Group(x, []QuantTensor{ws[0], bad}); ok {
			t.Fatal("accepted invalid weight")
		}
	}
	if _, ok := QMatMulF32Group(tensor.New(tensor.F32, tensor.Shape{16, k}), ws); ok {
		t.Fatal("accepted AMX-sized group")
	}
	x.Storage().F32()[3] = float32(math.NaN())
	if got, ok := QMatMulF32Group(x, ws); ok || got[0] != nil {
		t.Fatal("nonfinite group returned output")
	}
}

func BenchmarkQ8Group(b *testing.B) {
	const k = 1024
	for _, sizes := range [][]int{{2048, 1024, 1024}, {3072, 3072}} {
		w := q8GroupWeights(b, k, sizes...)
		for _, rows := range []int{1, 3, 8} {
			x := tensor.WrapFloat32(tensor.Shape{rows, k}, benchF32(rows*k))
			for _, group := range []bool{false, true} {
				b.Run(fmt.Sprintf("%dx%d/group=%t", len(w), rows, group), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						if group {
							if _, ok := QMatMulF32Group(x, w); !ok {
								b.Fatal("declined")
							}
						} else {
							for _, weight := range w {
								if rows == 1 {
									if _, err := QMatMul(x, weight.Data, Q8_0, weight.Shape[0], k); err != nil {
										b.Fatal(err)
									}
								} else if _, ok := QMatMulDecodeRows(x, weight.Data, Q8_0, weight.Shape[0], k); !ok {
									b.Fatal("declined")
								}
							}
						}
					}
				})
			}
		}
	}
}
