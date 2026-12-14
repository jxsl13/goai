//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedBatchProjectionCache(t *testing.T) {
	requireMetalProfile(t)
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires Apple M2")
	}
	const rows, k, n = 64, 256, 512
	const expandedBytes = n * k * 2
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		t.Run(fmt.Sprint(qt), func(t *testing.T) {
			metal.DisableWeightCacheForTest(t)
			metal.SetWeightCacheGB(float64(expandedBytes+4096) / 1e9)
			values := tensor.New(tensor.F32, tensor.Shape{n, k})
			for i := range n * k {
				values.Storage().F32()[i] = float32((i*97)%201-100) / 200
			}
			raw, err := gguf.Quantize(values, qt)
			if err != nil {
				t.Fatal(err)
			}
			dev := metal.Backend{}
			w, err := dev.UploadDecodeWeight(raw, uint32(qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = w.Close() })
			input := tensor.New(tensor.F32, tensor.Shape{rows, k})
			for i := range rows * k {
				input.Storage().F32()[i] = float32((i*31)%89-44) / 80
			}
			want, err := gguf.QMatMul(input, raw, qt, n, k)
			if err != nil {
				t.Fatal(err)
			}
			x := profileBuffer(t, input.Storage().F32())
			got := make([]float32, rows*n)
			out := profileBuffer(t, got)

			for run := range 2 {
				var trace backend.RecorderProfile
				r, err := dev.NewDecodeProfilingRecorder(12, &trace)
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				r.(interface{ SetBatchWeightCache(bool) }).SetBatchWeightCache(true)
				if err := r.QMatMulResident(x, w, out, rows); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				var fills int
				for _, e := range trace.Events {
					if e.Label == "qmatmul.wide.expand" {
						fills++
					}
				}
				if fills != 1-run || trace.OmittedMPS != 1 {
					t.Fatalf("run %d: expansion dispatches=%d, GEMMs=%d", run, fills, trace.OmittedMPS)
				}
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				var error2, energy2 float64
				for i, ref := range want.Storage().F32() {
					delta := float64(got[i] - ref)
					error2 += delta * delta
					energy2 += float64(ref) * float64(ref)
				}
				if nrmse := math.Sqrt(error2 / energy2); !(nrmse <= 0.001) {
					t.Fatalf("run %d: CPU projection NRMSE %.6g", run, nrmse)
				}
			}
			hits, misses, bytes := metal.WeightCacheStats()
			if hits != 1 || misses != 1 || bytes != expandedBytes {
				t.Fatalf("cache hits=%d misses=%d bytes=%.0f", hits, misses, bytes)
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			if _, _, bytes := metal.WeightCacheStats(); bytes != 0 {
				t.Fatalf("weight close retained %.0f bytes", bytes)
			}
		})
	}
}
