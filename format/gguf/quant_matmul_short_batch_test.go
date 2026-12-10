package gguf

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestQMatMulShortBatchMatchesOrderedDot(t *testing.T) {
	const k = 256
	for _, n := range []int{1, 2, 7, 10} {
		w := tensor.FromFloat32(tensor.Shape{n, k}, benchF32(n*k))
		for _, qt := range []QuantType{Q4_K, Q6_K, Q8_0, Q4_0} {
			raw, err := Quantize(w, qt)
			if err != nil {
				t.Fatal(err)
			}
			decoded, err := (QuantTensor{GGType: uint32(qt), Shape: w.Shape(), Data: raw}).Dequantize()
			if err != nil {
				t.Fatal(err)
			}
			weights := decoded.Storage().F32()
			for _, m := range []int{2, 3, 7} {
				x := tensor.FromFloat32(tensor.Shape{m, k}, benchF32(m*k))
				values := x.Storage().F32()
				values[0] = math.SmallestNonzeroFloat32
				values[k] = math.Float32frombits(0x7fc00123)
				got, err := QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				for i := range m {
					for j := range n {
						var want float64
						for p := range k {
							want += float64(values[i*k+p]) * float64(weights[j*k+p])
						}
						if math.Float32bits(got.Storage().F32()[i*n+j]) != math.Float32bits(float32(want)) {
							t.Fatalf("quant %d [%d,%d,%d] at %d,%d: got %08x, want %08x", qt, m, n, k, i, j, math.Float32bits(got.Storage().F32()[i*n+j]), math.Float32bits(float32(want)))
						}
					}
				}
			}
		}
	}
}

func TestQuantScratchPoolSteadyState(t *testing.T) {
	_, holder := borrowQuantScratch(5632)
	releaseQuantScratch(holder)
	allocs := testing.AllocsPerRun(100, func() {
		_, holder := borrowQuantScratch(5632)
		releaseQuantScratch(holder)
	})
	if allocs != 0 {
		t.Fatalf("steady-state scratch allocs = %g, want 0", allocs)
	}
	values, holder := borrowQuantScratch(maxQuantScratchFloats + 1)
	if holder != nil || cap(values) <= maxQuantScratchFloats {
		t.Fatalf("oversize scratch holder=%p cap=%d, want unpooled", holder, cap(values))
	}
}
