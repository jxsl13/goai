//go:build goexperiment.simd

package cpu

import (
	"math"
	"simd/archsimd"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16WideMatchesPortable(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("packed BF16 projection instructions unavailable")
	}
	t.Run("wide panels", func(t *testing.T) {
		checkResidentBF16WideMatchesPortable(t, 129, 288, 516, true)
	})
	if gemmHasAVX512 {
		t.Run("direct 32 rows", func(t *testing.T) {
			checkResidentBF16WideMatchesPortable(t, 32, 512, 576, false)
		})
		t.Run("direct 64 rows", func(t *testing.T) {
			checkResidentBF16WideMatchesPortable(t, 64, 512, 576, false)
		})
	}
}

func checkResidentBF16WideMatchesPortable(t *testing.T, m, n, k int, panels bool) {
	t.Helper()
	x := tensor.New(tensor.F32, tensor.Shape{m, k})
	for i := range x.Numel() {
		x.Storage().F32()[i] = float32(i%17-8) / 8
	}
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Numel() {
		w.Storage().F32()[i] = float32(i%13-6) / 4
	}
	raw, err := gguf.Quantize(w, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	want, err := gguf.QMatMul(x, raw, gguf.BF16, n, k)
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, m*n)
	resident := handle.(*residentBF16Weight)
	product := resident.matmul
	if panels {
		product = resident.matmulWide
	}
	if !product(x.Storage().F32(), got, m) {
		t.Fatal("BF16 projection did not use the packed kernel")
	}
	if !slices.Equal(got, want.Storage().F32()) {
		t.Fatal("wide packed projection differs from portable BF16")
	}
}

func TestResidentBF16AVX2DecodeKeepsFeatureOrder(t *testing.T) {
	if !gemmHasFMA || !archsimd.X86.AVX2() {
		t.Skip("AVX2 and FMA unavailable")
	}
	const cols = 16
	for _, k := range []int{1, 2, 3, 4, 5, 6, 7, 8, 23, 576} {
		input := make([]float32, k)
		packed := make([]uint16, k*cols)
		var want, got [cols]float32
		for feature := range k {
			x := math.Float32frombits(0x3f800000 + uint32(feature*1237%1000003))
			if feature%3 == 0 {
				x = -x
			}
			input[feature] = x
			for col := range cols {
				bits := uint16(0x3d00 + (feature*19+col*37)%513)
				packed[feature*cols+col] = bits
				w := math.Float32frombits(uint32(bits) << 16)
				want[col] = float32(math.FMA(float64(x), float64(w), float64(want[col])))
			}
		}

		checkpointBF16Tile1x16AVX2(&input[0], &packed[0], &got[0], k, k, cols)
		for col := range got {
			if math.Float32bits(got[col]) != math.Float32bits(want[col]) {
				t.Fatalf("k=%d, column %d: got bits %08x, want %08x", k, col, math.Float32bits(got[col]), math.Float32bits(want[col]))
			}
		}
	}
}
