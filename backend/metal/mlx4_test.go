//go:build darwin && cgo

package metal_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// TestMetalMLX4MatchesCPU multiplies resident MLX4 weights on Metal and
// compares with the CPU reference. Fewer than 32 rows take the cooperative
// matrix-vector kernel, 96 and 300 rows the short prefill kernel (binary16
// activations, hence the looser bound; its exact check is
// TestMLX4ShortPrefill), and narrow 512-row or larger 520-row batches the binary16 expansion and
// GEMM, which reproduces the CPU within 1e-4 (an MLX4 weight fits binary16
// almost exactly). Output counts that are not a multiple of the
// channels per SIMD group (two below 4096 outputs, four from there) exercise
// the unused channels.
func TestMetalMLX4MatchesCPU(t *testing.T) {
	if !metal.Available() {
		t.Skip("metal device unavailable")
	}
	for _, tc := range []struct {
		m, n, k int
		tol     float64
	}{
		{1, 1, 64, 2e-5}, {1, 7, 256, 2e-5}, {1, 129, 1024, 2e-5}, {3, 64, 512, 2e-5},
		{1, 4096, 128, 2e-5}, {1, 4099, 64, 2e-5}, {2, 4102, 128, 2e-5},
		{16, 136, 2048, 2e-5}, {96, 136, 2048, 3e-2}, {300, 520, 2048, 3e-2}, {520, 520, 2048, 1e-4},
		{512, 1024, 512, 1e-4},
		// The last threadgroup has just one 64-value group. The odd
		// number of groups also leaves alternate rows four-byte aligned.
		{520, 520, 1088, 1e-4},
	} {
		x := tensor.New(tensor.F32, tensor.Shape{tc.m, tc.k})
		for i, v := range qmRand(tc.m*tc.k, 81) {
			x.Storage().F32()[i] = float32(v)
		}
		// Scale and shift each 64-value group differently, so that every
		// group has its own scale and bias and a mixed-up group shows.
		values := qmRand(tc.n*tc.k, 82)
		for i := range values {
			group := float64(i / 64 % 7)
			values[i] = values[i]*(0.6+0.1*group) + 0.03*(group-3)
		}
		w, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{tc.n, tc.k}, values), gguf.MLX4)
		if err != nil {
			t.Fatal(err)
		}
		want, err := gguf.QMatMul(x, w, gguf.MLX4, tc.n, tc.k)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := metal.Backend{}.UploadQuant(w, uint32(gguf.MLX4), tc.n, tc.k)
		if err != nil {
			t.Fatalf("M=%d N=%d K=%d upload: %v", tc.m, tc.n, tc.k, err)
		}
		got, err := resident.(*metal.ResidentQWeight).QMatMul(x)
		resident.Close()
		if err != nil {
			t.Fatalf("M=%d N=%d K=%d: %v", tc.m, tc.n, tc.k, err)
		}
		var worst float64
		for i, g := range got.Storage().F32() {
			v := want.Storage().F32()[i]
			worst = max(worst, math.Abs(float64(g-v))/max(1, math.Abs(float64(v))))
		}
		if !(worst <= tc.tol) {
			t.Fatalf("M=%d N=%d K=%d: largest relative difference %.3g > %g", tc.m, tc.n, tc.k, worst, tc.tol)
		}
	}
}
