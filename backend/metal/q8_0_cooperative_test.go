//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// TestMetalQMatMulQ8_0CooperativeMatchesScalar mirrors the Q4_K/Q6_K cooperative
// parity tests: the cooperative kernel keeps the scalar kernel's per-element
// arithmetic but reduces per-lane partials with simd_sum, so it is held to the same
// 2e-5 relative bar rather than to bit-identity. Odd N exercises the tail row where
// a threadgroup's second simdgroup has no work.
func TestMetalQMatMulQ8_0CooperativeMatchesScalar(t *testing.T) {
	if !metal.Available() {
		t.Skip("metal device unavailable")
	}
	for _, tc := range []struct{ k, n int }{{2048, 7}, {256, 8}, {512, 1}, {4096, 3}, {2048, 64}, {2080, 257},
		{256, 256}, {512, 2048}, {544, 1031}, {2048, 512}} {
		x := tensor.New(tensor.F32, tensor.Shape{1, tc.k})
		for i, value := range qmRand(tc.k, 31) {
			x.Storage().F32()[i] = float32(value)
		}
		w := tensor.FromFloat64(tensor.Shape{tc.n, tc.k}, qmRand(tc.n*tc.k, 32))
		wq, err := gguf.Quantize(w, gguf.Q8_0)
		if err != nil {
			t.Fatal(err)
		}
		previous := metal.SetQ8_0Cooperative(false)
		scalar, err := metal.QMatMulQ8_0(x, wq, tc.n, tc.k)
		if err != nil {
			metal.SetQ8_0Cooperative(previous)
			t.Fatal(err)
		}
		metal.SetQ8_0Cooperative(true)
		cooperative, err := metal.QMatMulQ8_0(x, wq, tc.n, tc.k)
		metal.SetQ8_0Cooperative(previous)
		if err != nil {
			t.Fatal(err)
		}
		var maxRel float64
		for i, want := range scalar.Storage().F32() {
			got := cooperative.Storage().F32()[i]
			den := math.Abs(float64(want))
			if den < 1 {
				den = 1
			}
			rel := math.Abs(float64(got-want)) / den
			if rel > maxRel {
				maxRel = rel
			}
			if rel > 2e-5 {
				t.Fatalf("k=%d n=%d element %d cooperative=%g scalar=%g relative=%g", tc.k, tc.n, i, got, want, rel)
			}
		}
		t.Logf("k=%d n=%d: Q8_0 cooperative vs scalar max relative difference %.3e", tc.k, tc.n, maxRel)
	}
}

func TestMetalQ8ShortRows(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)

	// Cover an odd output width and a final partial group of weight blocks.
	const k, n = 1056, 257
	raw, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 39)), gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := metal.UploadQWeightQ8_0(raw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = weight.Close() })
	previous := metal.SetQ8_0Cooperative(true)
	t.Cleanup(func() { metal.SetQ8_0Cooperative(previous) })
	for _, m := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 15} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			input := tensor.New(tensor.F32, tensor.Shape{m, k})
			for i, v := range qmRand(m*k, 56) {
				input.Storage().F32()[i] = float32(v / 8)
			}
			reference, err := gguf.QMatMul(input, raw, gguf.Q8_0, n, k)
			if err != nil {
				t.Fatal(err)
			}
			want := reference.Storage().F32()
			check := func(name string, got []float32) {
				t.Helper()
				for i, v := range got {
					scale := max(1, math.Abs(float64(want[i])))
					if d := math.Abs(float64(v) - float64(want[i])); !(d <= 2e-5*scale) {
						t.Fatalf("%s logit %d: got %g, want %g", name, i, v, want[i])
					}
				}
			}

			direct, err := metal.QMatMulQ8_0(input, raw, n, k)
			if err != nil {
				t.Fatal(err)
			}
			check("direct", direct.Storage().F32())
			resident, err := weight.QMatMul(input)
			if err != nil {
				t.Fatal(err)
			}
			check("resident", resident.Storage().F32())

			const canary = -123456
			data := make([]float32, (m+1)*n)
			for i := m * n; i < len(data); i++ {
				data[i] = canary
			}
			x := profileBuffer(t, input.Storage().F32())
			y := profileBuffer(t, data)
			rec, err := metal.NewProfilingRecorder(4)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			if err = rec.QMatMulResident(x, weight, y, m); err != nil {
				t.Fatal(err)
			}
			if err = rec.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			shared := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool {
				return e.Label == "qmatmul.q8_0.rows"
			})
			if shared != (m >= 2) {
				t.Fatalf("shared projection=%t for %d rows", shared, m)
			}
			if err = y.DownloadF32(data); err != nil {
				t.Fatal(err)
			}
			check("recorder", data[:m*n])
			for i, v := range data[m*n:] {
				if v != canary {
					t.Fatalf("wrote past the output at %d", i)
				}
			}
		})
	}
}

func TestMetalQ8MatrixShortRows(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)

	// Cover partial output and token tiles as well as a square projection at the crossover.
	for _, shape := range [][3]int{
		{6, 512, 2049}, {5, 1056, 8193}, {4, 2048, 2048}, {9, 2048, 2049},
		{15, 2048, 2049}, {17, 2048, 2049}, {47, 2048, 2049}, {64, 2048, 2049},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		t.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(t *testing.T) { checkMetalQ8Matrix(t, m, k, n, false) })
	}
	// Exercise both packed input precisions, the ninth through sixteenth
	// tiles and a partial final group on the mapped-weight path.
	for _, shape := range [][3]int{
		{8, 1024, 1024}, {14, 1024, 3073}, {16, 3072, 1024}, {17, 1024, 1024},
		{32, 1024, 1024}, {65, 1024, 2049}, {69, 3072, 1024}, {128, 1024, 2048},
	} {
		m, k, n := shape[0], shape[1], shape[2]
		t.Run(fmt.Sprintf("mapped/%dx%dx%d", m, k, n), func(t *testing.T) { checkMetalQ8Matrix(t, m, k, n, true) })
	}
}

func checkMetalQ8Matrix(t *testing.T, m, k, n int, mapped bool) {
	t.Helper()
	raw, err := gguf.Quantize(tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 13)), gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := metal.UploadQWeightQ8_0(raw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = weight.Close() })
	previous := metal.SetQ8_0Cooperative(true)
	t.Cleanup(func() { metal.SetQ8_0Cooperative(previous) })
	input := tensor.New(tensor.F32, tensor.Shape{m, k})
	for i, v := range qmRand(m*k, 27) {
		input.Storage().F32()[i] = float32(v / 16)
	}
	want, err := gguf.QMatMul(input, raw, gguf.Q8_0, n, k)
	if err != nil {
		t.Fatal(err)
	}

	check := func(name string, got []float32) {
		t.Helper()
		for i, reference := range want.Storage().F32() {
			scale := max(1, math.Abs(float64(reference)))
			if d := math.Abs(float64(got[i]) - float64(reference)); !(d <= 2e-5*scale) {
				t.Fatalf("%s logit %d: got %g, want %g", name, i, got[i], reference)
			}
		}
	}
	direct, err := metal.QMatMulQ8_0(input, raw, n, k)
	if err != nil {
		t.Fatal(err)
	}
	check("direct", direct.Storage().F32())
	resident, err := weight.QMatMul(input)
	if err != nil {
		t.Fatal(err)
	}
	check("resident", resident.Storage().F32())

	const canary = -123456
	data := make([]float32, (m+1)*n)
	for i := m * n; i < len(data); i++ {
		data[i] = canary
	}
	x, y := profileBuffer(t, input.Storage().F32()), profileBuffer(t, data)
	var profile backend.RecorderProfile
	rec, err := (metal.Backend{}).NewDecodeProfilingRecorder(8, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if mapped {
		rec.(interface{ DisableExpandedWeightCache() }).DisableExpandedWeightCache()
	}
	for range 2 {
		if err := rec.QMatMulResident(x, weight, y, m); err != nil {
			t.Fatal(err)
		}
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	var labels []string
	for _, event := range profile.Events {
		labels = append(labels, event.Label)
	}
	const pack, project = "qmatmul.q8_0.matrix.pack", "qmatmul.q8_0.matrix"
	expected := []string{pack, project, pack, project}
	// Large aligned products take the binary32 prompt path instead.
	if (metal.Backend{}).SupportsF32Q8Prefill() && m > 64 && k%32 == 0 && n%64 == 0 && k*n >= 1<<20 {
		expected = []string{"qmatmul.q8_0.prefill_f32", "qmatmul.q8_0.prefill_f32"}
		// It adds the k products of an output in order, so the same loop on
		// the CPU gives the same bits.
		dequantized, err := gguf.Dequantize(raw, gguf.Q8_0, n*k)
		if err != nil {
			t.Fatal(err)
		}
		inputs, weights := input.Storage().F32(), dequantized.Storage().F32()
		check = func(name string, got []float32) {
			t.Helper()
			for i, v := range got {
				row, column := inputs[i/n*k:][:k], weights[i%n*k:][:k]
				var sum float32
				for j, a := range row {
					sum = float32(math.FMA(float64(a), float64(column[j]), float64(sum)))
				}
				if v != sum {
					t.Fatalf("%s logit %d: got %g, want %g", name, i, v, sum)
				}
			}
		}
	}
	if !slices.Equal(labels, expected) {
		t.Fatalf("Q8 matrix dispatches: %v, want %v", labels, expected)
	}
	if err := y.DownloadF32(data); err != nil {
		t.Fatal(err)
	}
	if m > 16 {
		want = roundedQuantProjectionReference(t, input, raw, gguf.Q8_0, n, k)
	}
	check("recorder", data[:m*n])
	for i, v := range data[m*n:] {
		if v != canary {
			t.Fatalf("wrote past the output at %d", i)
		}
	}
}
