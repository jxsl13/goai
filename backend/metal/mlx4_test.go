//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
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

// Use exactly one nonzero input per row to isolate code and parameter
// addressing from summation order. The amplitude does not fit in FP16.
func TestMLX4GroupedPromptF32(t *testing.T) {
	dev := metal.Backend{}
	if !metal.Available() || metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro timestamps")
	}
	const k, n = 576, 512
	data, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 42)), gguf.MLX4)
	if err != nil {
		t.Fatal(err)
	}
	decoded, err := gguf.Dequantize(data, gguf.MLX4, n*k)
	if err != nil {
		t.Fatal(err)
	}
	w, err := dev.UploadDecodeWeight(data, uint32(gguf.MLX4), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	for _, tc := range []struct {
		rows    int
		enabled bool
	}{{31, true}, {32, true}, {74, false}, {74, true}, {255, true}, {256, true}} {
		t.Run(fmt.Sprintf("%d/%t", tc.rows, tc.enabled), func(t *testing.T) {
			active := tc.enabled && tc.rows >= 32 && tc.rows < 256
			input := make([]float32, tc.rows*k)
			for i := range tc.rows {
				v := float32(1)
				if active {
					v = 65536.25
				}
				input[i*k+(i*37+31)%k] = v
			}
			x := profileBuffer(t, input)
			got := make([]float32, tc.rows*n)
			out := profileBuffer(t, got)
			var trace backend.RecorderProfile
			r, err := dev.NewDecodeProfilingRecorder(32, &trace)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			r.(interface{ SetGroupedExpertPrefill(bool) }).SetGroupedExpertPrefill(tc.enabled)
			if !tc.enabled {
				// Grouping routed experts alone must preserve the dense path.
				r.(interface{ SetGroupedExpertsOnly(bool) }).SetGroupedExpertsOnly(true)
			}
			if err := r.QMatMulResident(x, w, out, tc.rows); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			used := false
			for _, ev := range trace.Events {
				used = used || ev.Label == "qmatmul.mlx4.prefill_f32"
			}
			if used != active {
				t.Fatalf("FP32 projection=%v, want %v", used, active)
			}
			if !active {
				return
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for row := range tc.rows {
				j := (row*37 + 31) % k
				for col := range n {
					want := input[row*k+j] * decoded.Storage().F32()[col*k+j]
					if got[row*n+col] != want {
						t.Fatalf("row %d col %d: %g, want %g", row, col, got[row*n+col], want)
					}
				}
			}
		})
	}
}
