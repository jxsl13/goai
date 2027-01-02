//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestShortPrefillMatchesExpandedWeights(t *testing.T) {
	device := metal.DeviceName()
	if !strings.HasPrefix(device, "Apple M2") {
		t.Skip("requires an M2 GPU")
	}
	requireMetalProfile(t)

	const referenceRows = 40
	shortRows := []int{2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32}
	type testShape struct {
		qt      gguf.QuantType
		fixture func(n, k int) []byte
		k, n    int
		label   string
		rows    []int
	}
	cases := []testShape{
		{gguf.Q4_K, syntheticQ4K, 768, 520, "qmatmul.short.q4_k", shortRows},
		{gguf.Q6_K, syntheticQ6K, 768, 520, "qmatmul.short.q6_k", shortRows},
	}
	if device == "Apple M2 Pro" {
		// 1,031 outputs leave an incomplete stripe and a ragged final matrix row tile.
		cases = append(cases, testShape{gguf.Q4_K, syntheticQ4K, 2048, 1031, "qmatmul.short.q4_k.striped", []int{25, 26, 27, 31, 32}})
	}
	for _, tc := range cases {
		t.Run(tc.label, func(t *testing.T) {
			k, n := tc.k, tc.n
			input := make([]float32, referenceRows*k)
			for i := range input {
				input[i] = float32(math.Sin(float64(i)*0.07)) / 1024
			}
			x := profileBuffer(t, input)
			raw := tc.fixture(n, k)
			weight, err := (metal.Backend{}).UploadQuant(raw, uint32(tc.qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = weight.Close() })
			project := func(t *testing.T, m int, wantShort bool) []float32 {
				t.Helper()
				const guard = -1234567
				y := make([]float32, m*n+n)
				for i := range y {
					y[i] = guard
				}
				out := profileBuffer(t, y)
				rec, err := metal.NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResident(x, weight.(*metal.ResidentQWeight), out, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				short := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label })
				if short != wantShort {
					t.Fatalf("M=%d short projection=%t, want %t (events %v)", m, short, wantShort, profile.Events)
				}
				if err := out.DownloadF32(y); err != nil {
					t.Fatal(err)
				}
				for j, v := range y[m*n:] {
					if v != guard {
						t.Fatalf("wrote past the last token at offset %d", j)
					}
				}
				return y[:m*n]
			}
			// A longer batch runs the expanded-weight MPS path on the same input rows.
			want := project(t, referenceRows, false)
			for _, m := range tc.rows {
				t.Run(fmt.Sprint(m), func(t *testing.T) {
					got := project(t, m, true)
					for i, v := range got {
						if v != want[i] {
							t.Fatalf("token %d output %d = %g, expanded weight gives %g", i/n, i%n, v, want[i])
						}
					}
				})
			}
		})
	}
}

func TestShortPrefillQ4K48MatchesTwoHalves(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires an M2 Pro")
	}
	requireMetalProfile(t)

	const rows, n, k = 48, 1031, 2048
	const guard = -1234567
	dev := metal.Backend{}
	weight, err := dev.UploadDecodeWeight(syntheticQ4K(n, k), uint32(gguf.Q4_K), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()

	input := make([]float32, rows*k)
	for i := range input {
		input[i] = float32((i*37+i/17*13)%509-254) / 1024
	}
	project := func(input []float32, wantWide bool) []float32 {
		t.Helper()
		m := len(input) / k
		x := profileBuffer(t, input)
		y := make([]float32, (m+1)*n)
		for i := range y {
			y[i] = guard
		}
		out := profileBuffer(t, y)
		var profile backend.RecorderProfile
		rec, err := dev.NewDecodeProfilingRecorder(8, &profile)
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
		wide := slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
			return event.Label == "qmatmul.short.q4_k.tile48"
		})
		if wide != wantWide {
			t.Fatalf("M=%d: 48-row dispatch=%t, want %t", m, wide, wantWide)
		}
		if err := out.DownloadF32(y); err != nil {
			t.Fatal(err)
		}
		for i, v := range y[m*n:] {
			if v != guard {
				t.Fatalf("M=%d: wrote past destination at offset %d", m, i)
			}
		}
		return y[:m*n]
	}

	const split = rows / 2 * k
	want := append(project(input[:split], false), project(input[split:], false)...)
	for i, got := range project(input, true) {
		if math.Float32bits(got) != math.Float32bits(want[i]) {
			t.Fatalf("row %d column %d: got %g, two projections give %g", i/n, i%n, got, want[i])
		}
	}
}

type coldProjectionFormat struct {
	name    string
	qt      gguf.QuantType
	fixture func(n, k, seed int) []byte
}

func TestShortPrefillColdWeightCost(t *testing.T) {
	if testing.Short() || !strings.HasPrefix(metal.DeviceName(), "Apple M2 Pro") {
		t.Skip("requires timing on an M2 Pro")
	}
	// Q4_K and Q6_K use the fused short kernel under the default cache policy.
	// Keep that routing, and check below that neither case reads cached expansions.
	t.Run("Q4_K", func(t *testing.T) {
		testColdProjection(t, coldProjectionFormat{"Q4_K", gguf.Q4_K, nil})
	})
	t.Run("Q6_K", func(t *testing.T) {
		testColdProjection(t, coldProjectionFormat{"Q6_K", gguf.Q6_K, nil})
	})

	metal.DisableWeightCacheForTest(t)
	for _, format := range []coldProjectionFormat{
		{"Q4_0", gguf.Q4_0, nil},
		{"Q4_1", gguf.Q4_1, nil},
		{"Q5_0", gguf.Q5_0, nil},
		{"Q5_1", gguf.Q5_1, nil},
		{"Q8_0", gguf.Q8_0, nil},
		{"Q2_K", gguf.Q2_K, nil},
		{"Q3_K", gguf.Q3_K, nil},
		{"Q5_K", gguf.Q5_K, nil},
		{"IQ2_XXS", gguf.IQ2_XXS, syntheticIQ2XXS},
		{"IQ2_XS", gguf.IQ2_XS, syntheticIQ2XS},
		{"IQ3_XXS", gguf.IQ3_XXS, syntheticIQ3XXS},
		{"IQ1_S", gguf.IQ1_S, syntheticIQ1S},
		{"IQ4_NL", gguf.IQ4_NL, syntheticIQ4NL},
		{"IQ3_S", gguf.IQ3_S, syntheticIQ3S},
		{"IQ2_S", gguf.IQ2_S, syntheticIQ2S},
		{"IQ4_XS", gguf.IQ4_XS, syntheticIQ4XS},
		{"IQ1_M", gguf.IQ1_M, syntheticIQ1M},
		{"BF16", gguf.BF16, nil},
		{"TQ1_0", gguf.TQ1_0, nil},
		{"TQ2_0", gguf.TQ2_0, nil},
		{"MXFP4", gguf.MXFP4, nil},
		{"Q1_0", gguf.Q1_0, nil},
	} {
		t.Run(format.name, func(t *testing.T) {
			testColdProjection(t, format)
		})
	}
}

func coldProjectionFixture(t testing.TB, format coldProjectionFormat, n, k, seed int) []byte {
	t.Helper()
	if format.fixture != nil {
		return format.fixture(n, k, seed)
	}
	values := make([]float32, n*k)
	for i := range values {
		values[i] = float32((i*73+seed*79)%509-254) / 1024
	}
	raw, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, values), format.qt)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func coldProjectionWeights(t testing.TB, format coldProjectionFormat, k, n, count int) ([]gpudecode.Weight, int) {
	t.Helper()
	const fixtureRows = 32
	// Rotate distinct resident matrices so repeated measurements stream weights from DRAM.
	var raw []byte
	weights := make([]gpudecode.Weight, count)
	for i := range weights {
		fixture := coldProjectionFixture(t, format, fixtureRows, k, i)
		if raw == nil {
			raw = make([]byte, n/fixtureRows*len(fixture))
		}
		copy(raw, fixture)
		for filled := len(fixture); filled < len(raw); filled *= 2 {
			copy(raw[filled:], raw[:filled])
		}
		weight, err := (metal.Backend{}).UploadDecodeWeight(raw, uint32(format.qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = weight.Close() })
		weights[i] = weight
	}
	return weights, len(raw)
}

func testColdProjection(t *testing.T, format coldProjectionFormat) {
	const k, n, count = 4096, 4096, 20
	weights, size := coldProjectionWeights(t, format, k, n, count)
	input := make([]float32, 8*k)
	for i := range input {
		input[i] = float32((i*37)%509-254) / 1024
	}
	x := profileBuffer(t, input)
	y := profileBuffer(t, make([]float32, 8*n))
	measure := func(rows int) float64 {
		t.Helper()
		rec, err := metal.NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		for _, weight := range weights {
			if err := rec.QMatMulResident(x, weight, y, rows); err != nil {
				t.Fatal(err)
			}
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		seconds := metal.LastGPUSeconds()
		if !(seconds > 0) || math.IsInf(seconds, 0) {
			t.Fatalf("invalid GPU timing for M=%d: %g", rows, seconds)
		}
		return seconds
	}

	hitsBefore, missesBefore, bytesBefore := metal.WeightCacheStats()
	measure(1)
	oneRow := math.Inf(1)
	for range 7 {
		oneRow = min(oneRow, measure(1))
	}
	t.Logf("M=1 %.1f µs, %.1f GB/s (%d resident matrices)", oneRow*1e6/count,
		float64(count*size)/oneRow/1e9, count)

	for rows := 2; rows <= 8; rows++ {
		measure(rows)
		one, batch := math.Inf(1), math.Inf(1)
		// Compare the lowest GPU times in alternating order. Queue load and
		// thermal throttling can delay an otherwise identical dispatch.
		for repeat := range 7 {
			if repeat%2 == 0 {
				one = min(one, measure(1))
				batch = min(batch, measure(rows))
			} else {
				batch = min(batch, measure(rows))
				one = min(one, measure(1))
			}
		}
		ratio := batch / one
		t.Logf("M=%d %.1f µs vs M=1 %.1f µs (%.2fx)", rows, batch*1e6/count, one*1e6/count, ratio)
		// Keep the regression gate for kernels already within the issue's
		// 2× limit. Other cases log the cost so their cliffs remain visible.
		if (format.qt == gguf.Q4_K || format.qt == gguf.Q5_K || format.qt == gguf.Q6_K || format.qt == gguf.Q8_0) && ratio > 2 {
			t.Errorf("M=%d cold weight projection took %.2fx the single-row time", rows, ratio)
		}
	}
	hits, misses, bytes := metal.WeightCacheStats()
	if hits != hitsBefore || misses != missesBefore || bytes != bytesBefore {
		t.Fatal("cold-weight sweep accessed the expanded-weight cache")
	}
}

// Each iteration streams a set of resident matrices in one command buffer.
func BenchmarkMappedProjectionTails(b *testing.B) {
	if metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro")
	}
	for _, format := range []coldProjectionFormat{{"Q4_K", gguf.Q4_K, nil}, {"Q6_K", gguf.Q6_K, nil}, {"MLX4", gguf.MLX4, nil}} {
		b.Run(format.name, func(b *testing.B) {
			k, n, count := 2048, 6144, 20
			if format.qt == gguf.MLX4 {
				// Keep the same total weight count with the wider 9B gate.
				k, n, count = 4096, 12288, 5
			}
			benchmarkMappedProjection(b, format, k, n, count, []int{
				8, 9, 10, 11, 12, 13, 16, 17, 18, 19,
				24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 43,
				48, 49, 50, 51, 56, 57, 58, 59,
			})
		})
	}
}

// BenchmarkMappedProjectionSlices crosses both pack parity and the
// output widths where more independent groups can beat weight reuse.
func BenchmarkMappedProjectionSlices(b *testing.B) {
	if metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro")
	}
	for _, format := range []coldProjectionFormat{{"Q4_K", gguf.Q4_K, nil}, {"Q6_K", gguf.Q6_K, nil}} {
		for _, shape := range [][2]int{{2048, 512}, {2048, 1024}, {6144, 2048}, {9728, 2560}, {8192, 3072}, {2048, 6144}} {
			k, n := shape[0], shape[1]
			b.Run(fmt.Sprintf("%s/K%d_N%d", format.name, k, n), func(b *testing.B) {
				count := max(4, (64<<20)/(k*n))
				benchmarkMappedProjection(b, format, k, n, count, []int{64, 65, 72, 80, 81, 96, 112, 128})
			})
		}
	}
}

func benchmarkMappedProjection(b *testing.B, format coldProjectionFormat, k, n, count int, lengths []int) {
	weights, _ := coldProjectionWeights(b, format, k, n, count)
	rows := slices.Max(lengths)
	input := make([]float32, rows*k)
	for i := range input {
		input[i] = float32(i*37%509-254) / 1024
	}
	x := profileBuffer(b, input)
	y := profileBuffer(b, make([]float32, rows*n))
	for _, rows := range lengths {
		b.Run(fmt.Sprint(rows), func(b *testing.B) {
			run := func() {
				r, err := (metal.Backend{}).NewDecodeRecorder()
				if err != nil {
					b.Fatal(err)
				}
				r.(interface{ DisableExpandedWeightCache() }).DisableExpandedWeightCache()
				for _, w := range weights {
					if err = r.QMatMulResident(x, w, y, rows); err != nil {
						break
					}
				}
				if err == nil {
					err = r.Finish()
				}
				r.Free()
				if err != nil {
					b.Fatal(err)
				}
			}
			run() // Compile this width's Metal pipeline before timing.
			for b.Loop() {
				run()
			}
		})
	}
}

// Compare one packed activation buffer with the same rows submitted as
// independent eight-row projections. Exercise both incomplete token tiles
// and output widths that do not fill the last group.
func TestMappedPrefillSharedPack(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	requireMetalProfile(t)
	// Exercise both output grids in one process. Their pipeline keys
	// must distinguish compact slices from 16-row slices for the same input.
	for _, n := range []int{1031, 3073, 4097, 1024, 2048, 4096} {
		t.Run(fmt.Sprintf("outputs=%d", n), func(t *testing.T) {
			checkMappedPrefillPack(t, n)
		})
	}
}

func checkMappedPrefillPack(t *testing.T, n int) {
	dev := metal.Backend{}
	for _, tc := range []struct {
		name    string
		qt      gguf.QuantType
		fixture func(int, int) []byte
	}{
		{"Q4_K", gguf.Q4_K, syntheticQ4K},
		{"Q5_K", gguf.Q5_K, func(n, k int) []byte {
			return coldProjectionFixture(t, coldProjectionFormat{"Q5_K", gguf.Q5_K, nil}, n, k, 19)
		}},
		{"Q6_K", gguf.Q6_K, syntheticQ6K},
	} {
		aligned := n%8 == 0
		if aligned && tc.qt == gguf.Q5_K {
			continue
		}
		t.Run(tc.name, func(t *testing.T) {
			k := 2048
			if tc.qt == gguf.Q5_K && n >= 4096 {
				k = 4096 // Select the wide Q5_K grid with a ragged final group.
			}
			raw := tc.fixture(n, k)
			weight, err := dev.UploadDecodeWeight(raw, uint32(tc.qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer weight.Close()
			referenceRows := 512
			if tc.qt == gguf.Q5_K {
				referenceRows = 128
			}
			input := make([]float32, referenceRows*k)
			for i := range input {
				input[i] = float32((i*37+i/17*13)%509-254) / 1024
			}
			wideTail := func(rows int) bool {
				switch rows {
				case 25, 26, 33, 34, 41, 42, 49, 57:
					return tc.qt != gguf.Q5_K
				}
				return false
			}
			project := func(x []float32) []float32 {
				t.Helper()
				m := len(x) / k
				dst := make([]float32, (m+1)*n)
				for i := range dst {
					dst[i] = -1234567
				}
				out := profileBuffer(t, dst)
				var profile backend.RecorderProfile
				rec, err := dev.NewDecodeProfilingRecorder(2*((m+31)/32)+8, &profile)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				rec.(interface{ DisableExpandedWeightCache() }).DisableExpandedWeightCache()
				if err := rec.QMatMulResident(profileBuffer(t, x), weight, out, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				packs := 0
				for _, event := range profile.Events {
					if wideTail(m) && event.Label == "qmatmul.short.q4_k.striped" {
						t.Fatalf("%d rows: mapped tail was split across stripes", m)
					}
					if event.Label == "qmatmul.short.pack" || event.Label == "qmatmul.q5_k.matrix.pack" {
						packs++
					}
				}
				wantPacks := 1
				// Aligned products above 128 share a padded pack.
				// Ragged products still split into separate packs.
				if !aligned && m > 128 || n >= 4096 && m > 64 && m <= 128 && (m+7)/8%2 != 0 {
					limit := 32
					if n >= 4096 || m <= 128 {
						limit = 64
					}
					wantPacks = (m + limit - 1) / limit
				}
				if packs != wantPacks {
					t.Fatalf("%d rows: got %d activation packs, want %d", m, packs, wantPacks)
				}
				if err := out.DownloadF32(dst); err != nil {
					t.Fatal(err)
				}
				for i, v := range dst[m*n:] {
					if v != -1234567 {
						t.Fatalf("%d rows: overwrote guard at %d", m, i)
					}
				}
				return dst[:m*n]
			}
			var want []float32
			for i := 0; i < referenceRows; i += 8 {
				want = append(want, project(input[i*k:(i+8)*k])...)
			}
			check := func(rows int) {
				t.Helper()
				got := project(input[:rows*k])
				// The packed tail precedes the full tiles. Isolate it without
				// changing the pipeline or its floating-point reduction order.
				full := rows - rows%8
				if rows == 17 || rows == 18 || wideTail(rows) {
					isolated := make([]float32, rows*k)
					copy(isolated[full*k:], input[full*k:rows*k])
					tail := project(isolated)
					if !slices.Equal(got[full*n:], tail[full*n:]) {
						t.Fatalf("%d rows: full tiles affected the tail", rows)
					}
					for i, v := range tail[:full*n] {
						if v != 0 {
							t.Fatalf("%d rows: tail leaked into full tile at %d", rows, i)
						}
					}
				}
				if (rows == 9 || rows == 17) && (tc.qt != gguf.Q5_K || min(n, k) >= 4096) {
					start := (rows - 1) * n
					metal.CheckProjectionTail(t, tc.qt, raw, input[(rows-1)*k:rows*k], got[start:])
					got = got[:start]
				}
				if wideTail(rows) || k == 4096 && (rows == 10 || rows == 18) {
					for row := full; row < rows; row++ {
						metal.CheckProjectionTail(t, tc.qt, raw, input[row*k:(row+1)*k], got[row*n:(row+1)*n])
					}
					got = got[:full*n]
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) {
						t.Fatalf("%d rows: [%d,%d] got %g, want %g", rows, i/n, i%n, v, want[i])
					}
				}
			}
			if aligned {
				// These widths also qualify for row-major expansion.
				// Check both output grids at the direct crossover.
				for _, rows := range []int{
					25, 26, 27, 33, 34, 41, 42, 49, 57, 58, 64, 65, 72, 73, 80, 81, 96, 97, 112, 113, 127, 128,
					129, 144, 145, 168, 169, 192, 193, 224, 225, 255, 256,
					257, 280, 281, 320, 321, 336, 337, 384, 385, 392, 393, 448,
					449, 457, 465, 473, 481, 489, 497, 511,
				} {
					check(rows)
				}
				return
			}
			// Cover every partial tile and both the shared and split paths.
			for rows := 3; rows <= 64; rows++ {
				check(rows)
			}
			if tc.qt == gguf.Q5_K {
				return // Q5_K expands weights above 64 rows.
			}
			for rows := 65; rows <= 128; rows++ {
				check(rows)
			}
			// Ragged output widths cannot use the row-major MPS path.
			for _, rows := range []int{129, 130, 153, 154, 159, 161, 162, 169, 170, 177, 185, 191, 224, 255, 256, 257, 511} {
				check(rows)
			}
		})
	}
}

// Select adjacent weights in every band to expose either swapped
// bytes or incorrect high bits in Q4_K, Q5_K and Q6_K blocks.
func TestMappedQuantBytePairs(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro")
	}
	const k, n = 512, 4097
	t.Run("Q4_K", func(t *testing.T) {
		raw := syntheticQ4K(n, k)
		// Alternate exact half scales 2^-12 and 2^5 across output rows.
		// Dividing the smaller scale by 16 must happen in float32.
		for row := range n {
			for block := range k / 256 {
				off := (row*(k/256) + block) * 144
				scale := byte(0x0c)
				if row%2 != 0 {
					scale = 0x50
				}
				raw[off+1], raw[off+3] = scale, scale-4
			}
		}
		checkQuantBytePairs(t, gguf.Q4_K, raw, n, k)
	})
	t.Run("Q4_K_two_row_tail", func(t *testing.T) {
		// At 18 rows the two-row tail needs at least 4096 inputs and
		// 1024 outputs. Leave a ragged output group as well.
		const k, n = 4096, 1025
		checkQuantBytePairs(t, gguf.Q4_K, syntheticQ4K(n, k), n, k)
	})
	t.Run("Q5_K", func(t *testing.T) {
		// Select the one-SIMD-group Q5_K projection and its compact packer.
		const k, n = 4096, 4096
		raw := coldProjectionFixture(t, coldProjectionFormat{"Q5_K", gguf.Q5_K, nil}, n, k, 19)
		// Unit scale and minimum keep every dequantized integer exact
		// in half precision, including values with the fifth bit set.
		for block := 0; block < len(raw); block += 176 {
			copy(raw[block:], []byte{0, 0x3c, 0, 0x3c})
		}
		checkQuantBytePairs(t, gguf.Q5_K, raw, n, k)
	})
	raw := syntheticQ6K(n, k)
	// Small signed scales make each selected integer exactly representable
	// in the kernel's half precision matrix fragments.
	for block := 0; block < len(raw); block += 210 {
		for i := range 16 {
			raw[block+192+i] = byte(i*2 - 15)
		}
	}
	// Exercise all 64 levels in each byte lane, in opposite orders.
	// Repeating the high pair across quarters tests both token tiles.
	for row := range 64 {
		for block := range k / 256 {
			off := (row*(k/256) + block) * 210
			for i := range 192 {
				level := row
				if i%2 != 0 {
					level = 63 - row
				}
				if i < 128 {
					raw[off+i] = byte(level&15) * 0x11
				} else {
					raw[off+i] = byte(level>>4) * 0x55
				}
			}
		}
	}
	t.Run("Q6_K", func(t *testing.T) { checkQuantBytePairs(t, gguf.Q6_K, raw, n, k) })
}

func checkQuantBytePairs(t *testing.T, qt gguf.QuantType, raw []byte, n, k int) {
	t.Helper()
	const rows = 64
	input := make([]float32, rows*k)
	for i := range rows {
		band := i / 2 % 8
		// Vary the input block across token tiles so a repeated vector
		// cannot silently produce the expected level.
		block := (band + i/16) % (k / 256)
		input[i*k+256*block+32*band+4*band+i%2] = 1
	}
	ref, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, k}, input), raw, qt, n, k)
	if err != nil {
		t.Fatal(err)
	}
	dev := metal.Backend{}
	weight, err := dev.UploadDecodeWeight(raw, uint32(qt), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	check := func(first, rows int) {
		t.Helper()
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer rec.Free()
		rec.(interface{ DisableExpandedWeightCache() }).DisableExpandedWeightCache()
		got := make([]float32, rows*n)
		out := profileBuffer(t, got)
		if err := rec.QMatMulResident(profileBuffer(t, input[first*k:(first+rows)*k]), weight, out, rows); err != nil {
			t.Fatal(err)
		}
		if err := rec.Finish(); err != nil {
			t.Fatal(err)
		}
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, want := range ref.Storage().F32()[first*n : (first+rows)*n] {
			if got[i] != want {
				t.Fatalf("%d rows, row %d column %d: got %g, want %g", rows, first+i/n, i%n, got[i], want)
			}
		}
	}
	// Check each tile against the CPU reference independently, then
	// exercise complete and partial groups with the same activations.
	for first := 0; first < rows; first += 8 {
		check(first, 8)
	}
	for _, width := range []int{7, 9, 10, 16, 17, 18, 23, 24, 25, 32, 33, 40, 48, 49, 56, 57, 64} {
		check(0, width)
	}
}
