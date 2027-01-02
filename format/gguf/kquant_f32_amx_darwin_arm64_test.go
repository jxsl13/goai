//go:build goexperiment.simd

package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestKQuantAMXF32Prefill(t *testing.T) {
	if !bf16amx.Eligible(32, 160, 256) {
		t.Skip("requires physical M2 AMX")
	}
	t.Run("short", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 512, []int{16, 17, 31})
	})
	t.Run("standard", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 256, []int{32, 63, 128, 257, 513, 33, 31})
	})
	t.Run("partial", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 6656, []int{2, 3, 4, 5, 8, 15})
	})
	t.Run("wide", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 8960, []int{257})
	})
}

func checkKQuantAMXF32Prefill(t *testing.T, k int, batches []int) {
	t.Helper()
	const n = 160
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	for _, qt := range []QuantType{Q4_K, Q6_K, Q5_0, Q8_0} {
		raw, err := Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		rowBytes, err := byteSize(uint32(qt), k)
		if err != nil {
			t.Fatal(err)
		}
		unpack := quantRowDecoder(qt)
		decode := func(dst []float32, row int) {
			unpack(dst, raw[row*rowBytes:][:rowBytes])
		}
		for _, rows := range batches {
			t.Run(fmt.Sprintf("%v/%d", qt, rows), func(t *testing.T) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				data := x.Storage().F32()
				for i := range data {
					data[i] = float32(math.Cos(float64(i) * .89))
				}
				output := make([]float32, rows*n)
				if !quantDecodeAMXF32(data, output, rows, n, k, decode) {
					t.Fatal("declined supported matrix")
				}
				exact, err := QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				if qt == Q5_0 || qt == Q8_0 && rows >= bf16amx.MinKQuantRows {
					fast, err := QMatMulF32(x, raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					if rows <= 4 {
						checkQ50Short(t, fast.Storage().F32(), data, raw, rows, n, k)
					} else if !slices.Equal(fast.Storage().F32(), output) {
						t.Fatalf("quant type %v skipped the FP32 tile", qt)
					}
				}
				for i, want := range exact.Storage().F32() {
					if diff := math.Abs(float64(output[i] - want)); diff > 2e-5*max(1, math.Abs(float64(want))) {
						t.Fatalf("output %d: SIMD %v, exact %v", i, output[i], want)
					}
				}

				data[(rows-1)*k] = math.Float32frombits(0x7fc01234)
				fallback, err := QMatMulF32(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				exact, err = QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.EqualFunc(fallback.Storage().F32(), exact.Storage().F32(), func(a, b float32) bool {
					return math.Float32bits(a) == math.Float32bits(b)
				}) {
					t.Fatal("nonfinite product differs from the exact fallback")
				}
			})
		}
	}
}

// Reproduce the vector reduction with eight independent scalar sums
// per accumulator pair. Single-row decode splits the two nibble halves.
// Decode with the portable unpacker so the reference shares no SIMD code.
func checkQ50Short(t *testing.T, got, x []float32, raw []byte, m, n, k int) {
	t.Helper()
	row := make([]float32, k)
	for col := range n {
		dequantQ5Into(row, raw[col*(k/blockElems)*q50BlockSize:], false)
		for r := range m {
			var lanes [16]float32
			var exact float64
			for i, w := range row {
				a := float64(x[r*k+i])
				lane := i % 8
				if m == 1 && i%blockElems >= blockElems/2 {
					lane += 8
				}
				lanes[lane] = float32(math.FMA(a, float64(w), float64(lanes[lane])))
				exact += a * float64(w)
			}
			for j := range 4 {
				lanes[j] += lanes[j+4]
				if m == 1 {
					lanes[j] += lanes[j+8] + lanes[j+12]
				}
			}
			want := (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
			v := got[r*n+col]
			if v != want || !(math.Abs(float64(v)-exact) <= 2e-5*max(1, math.Abs(exact))) {
				t.Fatalf("row %d col %d got %g want %g exact %g", r, col, v, want, exact)
			}
		}
	}
}

func TestQ50SingleF32(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires physical M2 AMX")
	}
	for _, shape := range [][2]int{{4096, 256}, {1024, 3136}, {128, 8192}} {
		n, k := shape[0], shape[1]
		input := tensor.New(tensor.F32, tensor.Shape{2, k})
		x, err := input.Slice(0, 1, 2)
		if err != nil {
			t.Fatal(err)
		}
		data := input.Storage().F32()[k:]
		for i := range data {
			data[i] = float32(math.Cos(float64(i) * .89))
		}
		matrix := tensor.WrapFloat32(tensor.Shape{n, k}, benchF32(n*k))
		raw, err := Quantize(matrix, Q5_0)
		if err != nil {
			t.Fatal(err)
		}
		fast, err := QMatMulF32(x, raw, Q5_0, n, k)
		if err != nil {
			t.Fatal(err)
		}
		checkQ50Short(t, fast.Storage().F32(), data, raw, 1, n, k)
		data[k-1] = math.Float32frombits(0x7fc01234)
		fallback, err := QMatMulF32(x, raw, Q5_0, n, k)
		if err != nil {
			t.Fatal(err)
		}
		want, err := QMatMul(x, raw, Q5_0, n, k)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range want.Storage().F32()[:n] {
			if math.Float32bits(fallback.Storage().F32()[i]) != math.Float32bits(v) {
				t.Fatalf("shape %v nonfinite fallback at %d", shape, i)
			}
		}
	}
}

func BenchmarkQ50ShortF32(b *testing.B) {
	const n, k = 1024, 3136
	raw := q50TestData(n * k / blockElems)
	for _, m := range []int{1, 2, 3, 4, 5, 8} {
		b.Run(fmt.Sprintf("rows=%d", m), func(b *testing.B) {
			x := tensor.WrapFloat32(tensor.Shape{m, k}, benchF32(m*k))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := QMatMulF32(x, raw, Q5_0, n, k); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
