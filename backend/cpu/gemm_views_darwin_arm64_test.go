//go:build !cgo && goexperiment.simd

package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestTrainingPanelLayout(t *testing.T) {
	for _, k := range []int{32, 36, 128, 516} {
		for _, features := range []bool{false, true} {
			rows, cols := 64, k
			if features {
				rows, cols = k, 64
			}
			stride := cols + 3
			src := make([]float32, rows*stride)
			for i := range src {
				src[i] = math.Float32frombits(uint32(i) * 0x9e3779b9)
			}
			dst := make([]float32, k*32+2)
			dst[0], dst[len(dst)-1] = 7, 9
			packTrainingPanel(dst[1:len(dst)-1], src, 32, k, stride, features)
			if dst[0] != 7 || dst[len(dst)-1] != 9 {
				t.Fatal("panel overrun")
			}
			for p := range k {
				for j := range 32 {
					offset := (32+j)*stride + p
					if features {
						offset = p*stride + 32 + j
					}
					if math.Float32bits(dst[1+p*32+j]) != math.Float32bits(src[offset]) {
						t.Fatalf("features=%v k=%d row=%d column=%d", features, k, p, j)
					}
				}
			}
		}
	}
}

func TestTrainingViewsF32(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires physical M2 tile support")
	}
	for _, size := range [][3]int{{32, 36, 64}, {32, 128, 384}, {128, 256, 768}, {512, 128, 128}, {1024, 64, 32}, {64, 32, 4096}} {
		m, k, n := size[0], size[1], size[2]
		for layout := range 4 {
			makeView := func(rows, cols int, tr bool, seed uint64) *tensor.Tensor {
				if tr {
					rows, cols = cols, rows
				}
				raw := tensor.Randn(tensor.F32, seed, tensor.Shape{rows, cols + 5})
				x, err := raw.Slice(1, 2, cols+2)
				if err != nil {
					t.Fatal(err)
				}
				if tr {
					x, err = x.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				return x
			}
			a, b := makeView(m, k, layout&1 != 0, 22), makeView(k, n, layout&2 != 0, 33)
			got := tensor.Full(tensor.F32, tensor.Shape{m, n}, -77)
			handled := matmulViewsF32(a, b, got, m, k, n)
			eligible := layout != 3 && (layout == 2 || n <= 2048) && (layout != 0 || m <= 256)
			if handled != eligible {
				t.Fatalf("%v layout %d handled=%v", size, layout, handled)
			}
			if !handled {
				continue
			}
			want := tensor.New(tensor.F32, got.Shape())
			if !matmulBatchedTransposedSIMDF32(a, b, want, m, k, n) {
				gemmF32(a.Contiguous().Storage().F32(), b.Contiguous().Storage().F32(), want.Storage().F32(), m, k, n)
			}
			for i, v := range got.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(want.Storage().F32()[i]) {
					t.Fatalf("%v layout %d index %d got %v want %v", size, layout, i, v, want.Storage().F32()[i])
				}
			}
		}
	}
}
