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
	testMappedBatchProjectionCache(t, 64, 512, "qmatmul.wide.expand", true)
}

func TestMappedBatchProjectionCacheTail(t *testing.T) {
	requireMetalProfile(t)
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires Apple M2 Pro")
	}
	for _, rows := range []int{257, 288, 319, 420, 511, 513, 544, 1023} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			t.Run("cached", func(t *testing.T) { testMappedBatchProjectionCache(t, rows, 512, "qmatmul.wide.expand", true) })
			t.Run("scratch", func(t *testing.T) { testMappedBatchProjectionCache(t, rows, 512, "qmatmul.wide.expand", false) })
		})
	}
}

func TestMappedBatchProjectionCacheFallback(t *testing.T) {
	requireMetalProfile(t)
	// A width not divisible by eight forces the transposed expansion,
	// including on devices that support mixed-type matrix products.
	testMappedBatchProjectionCache(t, 256, 516, "dequant.", true)
}

func testMappedBatchProjectionCache(t *testing.T, rows, n int, expansion string, retain bool) {
	t.Helper()
	const k = 256
	expandedBytes := n * k * 2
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
			const guard = -1234567
			got := make([]float32, (rows+1)*n)
			for i := range got {
				got[i] = guard
			}
			out := profileBuffer(t, got)

			for run := range 2 {
				var trace backend.RecorderProfile
				r, err := dev.NewDecodeProfilingRecorder(12, &trace)
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				r.(interface{ SetBatchWeightCache(bool) }).SetBatchWeightCache(retain)
				if err := r.QMatMulResident(x, w, out, rows); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				var fills, tails int
				for _, e := range trace.Events {
					if strings.HasPrefix(e.Label, "qmatmul.short.q") {
						tails++
					}
					if strings.HasPrefix(e.Label, expansion) {
						fills++
					}
				}
				if rows%64 != 0 && tails != 1 {
					t.Fatalf("run %d: tail dispatches=%d, want 1", run, tails)
				}
				wantFills := 1
				if retain {
					wantFills -= run
				}
				if fills != wantFills || trace.OmittedMPS != 1 {
					t.Fatalf("run %d: expansion dispatches=%d, GEMMs=%d", run, fills, trace.OmittedMPS)
				}
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				for _, x := range got[rows*n:] {
					if x != guard {
						t.Fatal("projection overwrote the output guard")
					}
				}
				// Check the final partial tile independently so a single
				// incorrect row cannot hide behind hundreds of correct ones.
				wantData := want.Storage().F32()
				for start := 0; start < rows; start += 64 {
					var error2, energy2 float64
					end := min(rows, start+64)
					for i, ref := range wantData[start*n : end*n] {
						delta := float64(got[start*n+i] - ref)
						error2 += delta * delta
						energy2 += float64(ref) * float64(ref)
					}
					if nrmse := math.Sqrt(error2 / energy2); !(nrmse <= 0.001) {
						t.Fatalf("run %d rows [%d,%d): CPU projection NRMSE %.6g", run, start, end, nrmse)
					}
				}
			}
			hits, misses, bytes := metal.WeightCacheStats()
			if !retain {
				if hits != 0 || misses != 0 || bytes != 0 {
					t.Fatalf("scratch projection touched cache: hits=%d misses=%d bytes=%.0f", hits, misses, bytes)
				}
			} else if hits != 1 || misses != 1 || bytes != float64(expandedBytes) {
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

func TestMappedBF16BatchProjectionCache(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	metal.DisableWeightCacheForTest(t)
	const rows, width = 129, 512
	const expandedBytes = width * width * 4
	values := tensor.New(tensor.F32, tensor.Shape{width, width})
	for i := range width {
		values.Storage().F32()[i*width+i] = 0x1p22
	}
	raw, err := gguf.Quantize(values, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	const name = "output.weight"
	model := mappedProjectionFixture(t, name, raw, gguf.BF16, width, width)
	t.Cleanup(func() { _ = model.Close() })
	dev := metal.Backend{}
	w, err := dev.MapDecodeWeight(model, name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = w.Close() })
	input := make([]float32, rows*width)
	for i := range input {
		input[i] = float32(i%17) * 0x1p-22
	}
	x := profileBuffer(t, input)
	got := make([]float32, len(input))
	out := profileBuffer(t, got)

	run := func(complete, enabled bool) {
		t.Helper()
		r, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		r.(interface{ SetBatchWeightCache(bool) }).SetBatchWeightCache(enabled)
		if err := r.QMatMulResident(x, w, out, rows); err != nil {
			t.Fatal(err)
		}
		if !complete {
			return
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, v := range got {
			if want := float32(i % 17); v != want {
				t.Fatalf("output %d = %g, want %g", i, v, want)
			}
		}
	}
	checkCache := func(wantHits, wantMisses int, wantBytes float64) {
		t.Helper()
		hits, misses, bytes := metal.WeightCacheStats()
		if hits != wantHits || misses != wantMisses || bytes != wantBytes {
			t.Fatalf("cache hits=%d misses=%d bytes=%.0f, want %d/%d/%.0f", hits, misses, bytes, wantHits, wantMisses, wantBytes)
		}
	}

	metal.SetWeightCacheGB(float64(expandedBytes/2) / 1e9)
	run(true, true)
	checkCache(0, 0, 0)

	metal.SetWeightCacheGB(float64(expandedBytes+4096) / 1e9)
	run(false, true) // Discard the first recording before it can populate the cache.
	checkCache(0, 1, expandedBytes)
	run(true, true)
	checkCache(0, 2, expandedBytes)
	run(true, true)
	checkCache(1, 2, expandedBytes)
	run(true, false)
	checkCache(1, 2, expandedBytes)
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	checkCache(1, 2, 0)
}
