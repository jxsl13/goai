//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
)

// IQ4_XS below 32 rows must keep full-precision activations and weights.
// Check every output against float64 accumulation, including the last
// partially populated tile and a guard row immediately beyond it.
func TestIQ4XSBatch(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, shape := range []struct{ k, n int }{{2048, 512}, {2304, 1056}, {2048, 4096}, {4096, 4096}, {2048, 4097}, {1024, 4096}} {
		t.Run(fmt.Sprintf("K%d_N%d", shape.k, shape.n), func(t *testing.T) { checkIQ4XSBatch(t, shape.k, shape.n) })
	}
}

func checkIQ4XSBatch(t *testing.T, k, n int) {
	const rows = 31
	raw := iq4Blocks(gguf.IQ4_XS, n+1, k)
	weight, err := UploadQWeightIQ4_XS(raw, n+1, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	// Start one block into the allocation to exercise the encoder offset.
	weight.n = n
	weight.offset = 136
	decoded, err := gguf.Dequantize(raw[136:136+n*k/256*136], gguf.IQ4_XS, n*k)
	if err != nil {
		t.Fatal(err)
	}
	w := decoded.Storage().F32()
	rng := rand.New(rand.NewPCG(2363, 31))
	input := make([]float32, rows*k)
	for i := range input {
		input[i] = rng.Float32() - 0.5
	}
	x, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	want := make([]float64, rows*n)
	for i := range rows {
		for j := range n {
			var sum float64
			for h, v := range w[j*k:][:k] {
				sum += float64(v) * float64(input[i*k+h])
			}
			want[i*n+j] = sum
		}
	}
	for _, m := range []int{2, 7, 8, 9, 16, 17, 24, 25, 31} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			const guard = 1234567
			got := make([]float32, (m+1)*n)
			for i := range got {
				got[i] = guard
			}
			out, err := NewDeviceBufferF32(got)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			rec, err := NewProfilingRecorder(8)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err := rec.QMatMulResident(x, weight, out, m); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			prof, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			batch := slices.ContainsFunc(prof.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.iq4_xs.batch" })
			if batch != (k >= 2048 && n%32 == 0 && (m >= 8 || n >= 4096)) {
				t.Fatalf("unexpected dispatch: %v", prof.Events)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for i := range m {
				scale := 1.0
				for _, v := range want[i*n:][:n] {
					scale = max(scale, math.Abs(v))
				}
				for j, v := range got[i*n:][:n] {
					if !(math.Abs(float64(v)-want[i*n+j]) <= 2e-5*scale) {
						t.Fatalf("row %d col %d: %g, want %g", i, j, v, want[i*n+j])
					}
				}
			}
			for _, v := range got[m*n:] {
				if v != guard {
					t.Fatal("overwrote the guard row")
				}
			}
		})
	}
}
