//go:build darwin && cgo

package metal

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Eligible pairs use FP32 matvec. Other short MLX4 batches use the prefill
// kernel, which decodes the 4-bit groups in place, instead of expanding the
// whole matrix to binary16. The kernel rounds each decoded weight and each
// activation to binary16 and accumulates in float32, so it must match a CPU
// product of the same rounded values up to the order of accumulation. Ragged
// output counts and row counts that split into several slices are included.
func TestMLX4ShortPrefill(t *testing.T) {
	testShortPrefill(t, gguf.MLX4, "qmatmul.short.mlx4", "dequant.mlx4.f16")
}

// Compare with the existing FP32 matvec on the same pair of inputs.
// Include a value outside binary16 range and a sentinel after the live rows.
func TestMLX4PairMatchesMatvec(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, shape := range [][2]int{{512, 512}, {2048, 1024}, {4096, 4096}, {12288, 1024}} {
		k, n := shape[0], shape[1]
		t.Run(fmt.Sprintf("K%d_N%d", k, n), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(uint64(k), uint64(n)))
			weights := tensor.New(tensor.F32, tensor.Shape{n, k})
			for i := range weights.Storage().F32() {
				weights.Storage().F32()[i] = rng.Float32() - 0.5
			}
			data, err := gguf.Quantize(weights, gguf.MLX4)
			if err != nil {
				t.Fatal(err)
			}
			w, err := (Backend{}).UploadDecodeWeight(data, uint32(gguf.MLX4), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			input := make([]float32, 2*k)
			for i := range input {
				input[i] = rng.Float32() - 0.5
			}
			input[len(input)-1] = 65536.25
			x, err := NewDeviceBufferF32(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			run := func(pair bool) []float32 {
				t.Helper()
				result := make([]float32, 3*n)
				for i := range result {
					result[i] = -1234567
				}
				out, err := NewDeviceBufferF32(result)
				if err != nil {
					t.Fatal(err)
				}
				defer out.Release()
				r, err := NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer r.Free()
				if err := r.recordResidentProjection(x, w, out, 2, false, pair); err != nil {
					t.Fatal(err)
				}
				if err := r.Finish(); err != nil {
					t.Fatal(err)
				}
				p, err := r.Profile()
				if err != nil {
					t.Fatal(err)
				}
				label := "qmatmul.mlx4"
				if pair {
					label += ".pair"
				}
				if len(p.Events) != 1 || p.Events[0].Label != label {
					t.Fatalf("expected %s, got %v", label, p.Events)
				}
				if err := out.DownloadF32(result); err != nil {
					t.Fatal(err)
				}
				for _, v := range result[2*n:] {
					if v != -1234567 {
						t.Fatal("overwrote the guard row")
					}
				}
				return result[:2*n]
			}
			want, got := run(false), run(true)
			for i, v := range got {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("row %d channel %d: paired %g, matvec %g", i/n, i%n, v, want[i])
				}
			}
		})
	}
}

// IQ4_XS takes the same short prefill kernel, decoding its nonlinear levels in
// place, rather than the binary16 expansion and a dense product. It must do
// so with the weight cache on as well, since the expansion it would cache
// reads almost four times the bytes. Batches under 32 rows, which never
// expanded, keep the exact single-precision kernel.
func TestIQ4XSShortPrefill(t *testing.T) {
	testShortPrefill(t, gguf.IQ4_XS, "qmatmul.short.iq4_xs", "dequant.iq4_xs.f16")
	SetWeightCacheGB(4)
	testShortPrefillCached(t, gguf.IQ4_XS, "qmatmul.short.iq4_xs", "dequant.iq4_xs.f16")
}

// IQ4_NL shares IQ4_XS's levels with one binary16 scale per 32 inputs.
func TestIQ4NLShortPrefill(t *testing.T) {
	testShortPrefill(t, gguf.IQ4_NL, "qmatmul.short.iq4_nl", "dequant.iq4_nl.f16")
	SetWeightCacheGB(4)
	testShortPrefillCached(t, gguf.IQ4_NL, "qmatmul.short.iq4_nl", "dequant.iq4_nl.f16")
}

// Q2_K and Q3_K decode their bit planes, per-16-input scales and (Q3_K) high
// bits in place too, Q4_1 its per-32-input scale and minimum, Q5_K its
// nibbles and fifth-bit plane, Q5_0 and Q5_1 their nibbles and fifth-bit
// masks, and Q4_0 its nibbles, with the weight cache off and on.
func TestLowKShortPrefill(t *testing.T) {
	for _, c := range []struct {
		typ          gguf.QuantType
		short, dense string
	}{
		{gguf.Q2_K, "qmatmul.short.q2_k", "dequant.q2_k.f16"},
		{gguf.Q3_K, "qmatmul.short.q3_k", "dequant.q3_k.f16"},
		{gguf.Q4_1, "qmatmul.short.q4_1", "dequant.q4_1.f16"},
		{gguf.Q5_K, "qmatmul.short.q5_k", "dequant.q5_k.f16"},
		{gguf.Q5_0, "qmatmul.short.q5_0", "dequant.q5_0.f16"},
		{gguf.Q5_1, "qmatmul.short.q5_1", "dequant.q5_1.f16"},
		{gguf.Q4_0, "qmatmul.short.q4_0", "dequant.q4_0.f16"},
	} {
		t.Run(c.short, func(t *testing.T) {
			testShortPrefill(t, c.typ, c.short, c.dense)
			SetWeightCacheGB(4)
			testShortPrefillCached(t, c.typ, c.short, c.dense)
		})
	}
}

// With the weight cache off, uploaded Q6_K batches of 32 rows or more decode
// in place instead of expanding to single precision on every call. Smaller
// batches keep their exact kernels.
func TestUncachedQ6KShortPrefill(t *testing.T) {
	testShortPrefill(t, gguf.Q6_K, "qmatmul.short.q6_k", "dequant.q6_k.f16")
}

func testShortPrefill(t *testing.T, typ gguf.QuantType, shortLabel, expandLabel string) {
	t.Helper()
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	SetWeightCacheGB(0)
	t.Cleanup(func() { SetWeightCacheGB(4) })
	testShortPrefillCached(t, typ, shortLabel, expandLabel)
}

func testShortPrefillCached(t *testing.T, typ gguf.QuantType, shortLabel, expandLabel string) {
	t.Helper()
	const rows = 214
	for _, shape := range []struct{ k, n int }{{2048, 520}, {1024, 1036}} {
		k, n := shape.k, shape.n
		var err error
		values := make([]float64, n*k)
		for i := range values {
			values[i] = math.Sin(float64(i)*0.013) + 0.3*math.Cos(float64(i)*0.0007)
		}
		var raw []byte
		if typ == gguf.IQ4_XS || typ == gguf.IQ4_NL {
			raw = iq4Blocks(typ, n, k) // there is no IQ4 quantizer
		} else if raw, err = gguf.Quantize(tensor.FromFloat64(tensor.Shape{n, k}, values), typ); err != nil {
			t.Fatal(err)
		}
		decoded, err := gguf.Dequantize(raw, typ, n*k)
		if err != nil {
			t.Fatal(err)
		}
		w := make([]float32, n*k)
		tensor.RoundToHalfF32(w, decoded.Storage().F32(), tensor.F16)
		input := make([]float32, rows*k)
		for i := range input {
			input[i] = float32(math.Sin(float64(i)*0.07)) / 4
		}
		a := make([]float32, len(input))
		tensor.RoundToHalfF32(a, input, tensor.F16)
		want := make([]float64, rows*n)
		for r := range rows {
			for c := range n {
				var sum float64
				for i, x := range a[r*k : (r+1)*k] {
					sum += float64(x) * float64(w[c*k+i])
				}
				want[r*n+c] = sum
			}
		}
		// Below exactRows, formats other than MLX4 keep their single-precision
		// kernel, so those rows are checked against unrounded values. Q5_K
		// keeps its single-precision kernel only at two rows and its binary16
		// matrix kernel from 3 to 64 rows. Q5_0 and Q5_1 rounded through
		// binary16 from eight rows before they decoded in place.
		exactRows, shortRows := 32, 32
		switch typ {
		case gguf.Q5_K:
			exactRows, shortRows = 3, 65
		case gguf.Q5_0, gguf.Q5_1:
			exactRows, shortRows = 8, 8
		case gguf.Q4_0:
			// Its binary16 matrix kernel takes up to 120 rows.
			exactRows, shortRows = 3, 121
		}
		wantExact := make([]float64, exactRows*n)
		for r := range exactRows {
			for c := range n {
				var sum float64
				for i, x := range input[r*k : (r+1)*k] {
					sum += float64(x) * float64(decoded.Storage().F32()[c*k+i])
				}
				wantExact[r*n+c] = sum
			}
		}

		var weight backend.ResidentWeight
		switch typ { // IQ4 and Q4_1 are recorder-only, not Backend uploads
		case gguf.IQ4_XS:
			weight, err = UploadQWeightIQ4_XS(raw, n, k)
		case gguf.IQ4_NL:
			weight, err = UploadQWeightIQ4_NL(raw, n, k)
		case gguf.Q4_1:
			weight, err = UploadQWeightQ4_1(raw, n, k)
		default:
			weight, err = (Backend{}).UploadQuant(raw, uint32(typ), n, k)
		}
		if err != nil {
			t.Fatal(err)
		}
		x, err := NewDeviceBufferF32(input)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range []int{2, 9, 17, 24, 48, 64, 100, rows} {
			t.Run(fmt.Sprintf("K%d_N%d_M%d", k, n, m), func(t *testing.T) {
				const guard = -12345
				got := make([]float32, (m+1)*n)
				for i := range got {
					got[i] = guard
				}
				out, err := NewDeviceBufferF32(got)
				if err != nil {
					t.Fatal(err)
				}
				defer out.Release()
				rec, err := NewProfilingRecorder(32)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.QMatMulResident(x, weight.(*ResidentQWeight), out, m); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				profile, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				short := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == shortLabel })
				expanded := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == expandLabel })
				pair := typ == gguf.MLX4 && m == 2 && n%8 == 0
				paired := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.mlx4.pair" })
				if pair != paired {
					t.Fatalf("paired projection %t, want %t", paired, pair)
				}
				exact := pair || typ != gguf.MLX4 && m < exactRows
				wantShort := typ == gguf.MLX4 && !pair || m >= shortRows
				if short != wantShort || expanded {
					t.Fatalf("short kernel %t, expansion %t; events %v", short, expanded, profile.Events)
				}
				want := want
				if exact {
					want = wantExact
				}
				for row := range m {
					scale := 1.0
					for _, v := range want[row*n:][:n] {
						scale = max(scale, math.Abs(v))
					}
					for col, v := range got[row*n:][:n] {
						if d := math.Abs(float64(v) - want[row*n+col]); !(d <= 2e-5*scale) {
							t.Fatalf("row %d column %d: got %g, want %g (row scale %g)", row, col, v, want[row*n+col], scale)
						}
					}
				}
				for _, v := range got[m*n:] {
					if v != guard {
						t.Fatal("wrote past the last row")
					}
				}
			})
		}
		x.Release()
		weight.Close()
	}
}

// iq4Blocks fills n rows of k inputs with IQ4_XS or IQ4_NL blocks: a small
// positive binary16 scale and random codes and, for IQ4_XS, random scale bits,
// so every band uses a different sub-scale (including negative ones) and
// every level appears.
func iq4Blocks(typ gguf.QuantType, n, k int) []byte {
	size, inputs := 136, 256
	if typ == gguf.IQ4_NL {
		size, inputs = 18, 32
	}
	rng := rand.New(rand.NewPCG(uint64(typ), uint64(n*k)))
	raw := make([]byte, n*k/inputs*size)
	for b := 0; b < len(raw); b += size {
		binary.LittleEndian.PutUint16(raw[b:], 0x1000+uint16(rng.IntN(0x400)))
		for i := 2; i < size; i++ {
			raw[b+i] = byte(rng.Uint32())
		}
	}
	return raw
}

// Compare each output with an independent 64-row dispatch. A single
// packed matrix must use the full row stride for every slice, including
// the last slice with only one active row in its final eight-row tile.
func TestMLX4SharedActivationPack(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	for _, n := range []int{512, 1027, 2048, 4096} {
		t.Run(fmt.Sprintf("N%d", n), func(t *testing.T) { testMLX4SharedPack(t, 512, n) })
	}
	t.Run("wide", func(t *testing.T) { testMLX4SharedPack(t, 4096, 4096) })
}

func testMLX4SharedPack(t *testing.T, k, n int) {
	const rows = 512
	rng := rand.New(rand.NewPCG(2500, 64))
	values := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range values.Storage().F32() {
		values.Storage().F32()[i] = rng.Float32() - 0.5
	}
	raw, err := gguf.Quantize(values, gguf.MLX4)
	if err != nil {
		t.Fatal(err)
	}
	weight, err := (Backend{}).UploadQuant(raw, uint32(gguf.MLX4), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer weight.Close()
	w := weight.(*ResidentQWeight)
	input := make([]float32, rows*k)
	for i := range input {
		input[i] = rng.Float32() - 0.5
	}
	var want []float32
	for first := 0; first < rows; first += 64 {
		end := min(first+64, rows)
		y, err := w.QMatMul(tensor.WrapFloat32(tensor.Shape{end - first, k}, input[first*k:end*k]))
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, y.Storage().F32()[:(end-first)*n]...)
	}
	x, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	cases := []int{184, 185, 192, 507, 512}
	if k == 4096 {
		// Exercise the first wide grid and the remainders that would
		// otherwise select a different reduction for the last rows.
		cases = []int{185, 192, 193, 201, 202, 209, 210, 257, 265, 266, 273, 274, 333, 449, 480, 507, 511, 512}
	} else if n < 4096 {
		cases = []int{129, 184, 257, 443, 449, 511, 512}
	}
	for _, m := range cases {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			got := make([]float32, (m+1)*n)
			const guard = 1234567
			for i := range got {
				got[i] = guard
			}
			out, err := NewDeviceBufferF32(got)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			rec, err := NewProfilingRecorder(64)
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			// Match the decoder scratch policy, including the 512-row fallback.
			rec.noWeightCache = true
			if err := rec.QMatMulResident(x, w, out, m); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			profile, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			var packs, products, wide int
			for _, ev := range profile.Events {
				switch ev.Label {
				case "qmatmul.short.pack":
					packs++
				case "qmatmul.short.mlx4.wide":
					wide++
					products++
				case "qmatmul.short.mlx4":
					products++
				}
			}
			if k == 4096 && wide != 1 {
				t.Fatalf("wide projections %d, want one", wide)
			}
			count := 1
			if k == 4096 && (m+7)/8%8 != 0 {
				count = 2
			} else if n >= 4096 && m == 184 {
				count = 3
			}
			for _, v := range got[m*n:] {
				if v != guard {
					t.Fatal("overwrote the guard row")
				}
			}
			if n < 4096 && m == 512 {
				// Aligned outputs use MPS. Ragged outputs use the FP32 matvec.
				matvec := slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.mlx4" })
				if packs != 0 || products != 0 || (n%8 == 0 && profile.OmittedMPS == 0) || (n%8 != 0 && !matvec) {
					t.Fatalf("unexpected 512-row fallback: %+v", profile)
				}
				return
			}
			if packs != count || products != count {
				t.Fatalf("got %d packs and %d products, want %d each", packs, products, count)
			}
			for i, v := range got[:m*n] {
				if math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("row %d column %d: got %g want %g", i/n, i%n, v, want[i])
				}
			}
		})
	}
}

func TestMLX4ShortPromptSampleRows(t *testing.T) {
	limit := 0
	if DeviceName() == "Apple M2 Pro" {
		limit = 64
	}
	for _, tc := range []struct {
		qt         uint32
		k, n, want int
	}{
		{qtMLX4, 4096, 12288, limit},
		{qtMLX4, 2048, 12288, 0},
		{qtMLX4, 4096, 4096, 0},
		{qtIQ4_XS, 4096, 12288, 0},
	} {
		w := ResidentQWeight{qt: tc.qt, k: tc.k, n: tc.n}
		if got := w.ShortPromptSampleRows(); got != tc.want {
			t.Errorf("type %d, %dx%d: got %d, want %d", tc.qt, tc.k, tc.n, got, tc.want)
		}
	}
}

// Compare the same eight matrix rows and one or two trailing dot products
// under the adjacent and prefix packing layouts. Alternate widths so the
// pipelines must also select the correct stride on reuse.
func TestMLX4TailSchedule(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal profiling")
	}
	for _, shape := range [][2]int{{4096, 1031}, {4096, 4096}, {12288, 1024}} {
		k, n := shape[0], shape[1]
		rng := rand.New(rand.NewPCG(uint64(k), uint64(n)))
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = rng.Float32() - .5
		}
		raw, err := gguf.Quantize(w, gguf.MLX4)
		if err != nil {
			t.Fatal(err)
		}
		weight, err := (Backend{}).UploadQuant(raw, qtMLX4, n, k)
		if err != nil {
			t.Fatal(err)
		}
		defer weight.Close()
		input := make([]float32, 24*k)
		for i := range input {
			input[i] = rng.Float32() - .5
		}
		project := func(x []float32, rows int) []float32 {
			return projectQwenRows(t, weight.(*ResidentQWeight), x, rows, n, true, "qmatmul.short.mlx4")
		}
		for _, rows := range []int{9, 10, 9} {
			got := project(input[8*k:], rows)
			want := project(input, 8+rows)[8*n:]
			if !slices.Equal(got, want) {
				t.Fatalf("inputs %d rows %d: different results across packing layouts", k, rows)
			}
		}
		// A 24-row projection uses matrix accumulation throughout.
		// Compare all unchanged rows exactly and each new trailing dot
		// with a float64 product of the same rounded operands.
		wantMatrix := project(input, 24)
		for _, rows := range []int{11, 12, 13, 16, 12, 11} {
			got := project(input, rows)
			full := rows
			if rows <= 12 && n%8 == 0 {
				full = 8
			}
			if !slices.Equal(got[:full*n], wantMatrix[:full*n]) {
				t.Fatalf("inputs %d rows %d: changed a matrix row", k, rows)
			}
			for i := full; i < rows; i++ {
				CheckProjectionTail(t, gguf.MLX4, raw, input[i*k:(i+1)*k], got[i*n:(i+1)*n])
			}
		}
		// A one-hot input selects an exact rounded weight. Cross the
		// 32-input bands and 64-input groups, then exercise both nibbles
		// of the last code byte in each tail layout.
		for _, rows := range []int{10, 11, 12} {
			columns := []int{0, 1, 31, 32, 63, 64, k - 65, k - 64, k - 33, k - 32}
			columns = append(columns[:rows-2], k-2, k-1)
			clear(input)
			for i, col := range columns {
				input[i*k+col] = 1
			}
			got := project(input, len(columns))
			rowBytes := len(raw) / n
			for _, row := range []int{0, n / 2, n - 1} {
				decoded, err := gguf.Dequantize(raw[row*rowBytes:(row+1)*rowBytes], gguf.MLX4, k)
				if err != nil {
					t.Fatal(err)
				}
				want := decoded.Cast(tensor.F16).Cast(tensor.F32).Storage().F32()
				for i, col := range columns {
					if v := got[i*n+row]; v != want[col] {
						t.Fatalf("inputs %d token %d output %d: got %g, want weight[%d]=%g", k, i, row, v, col, want[col])
					}
				}
			}
		}
	}
}

// A Q5 row can end halfway through a 256-input superblock. Use a single
// nonzero activation per row to check every output and both half roundings.
func TestLegacyQ5BandPairs(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, tc := range []struct {
		qt    gguf.QuantType
		k, n  int
		label string
	}{
		{gguf.Q5_0, 1152, 4096, "qmatmul.short.q5_0"},
		{gguf.Q5_1, 576, 4097, "qmatmul.short.q5_1"},
	} {
		t.Run(tc.label, func(t *testing.T) {
			k, n := tc.k, tc.n
			rng := rand.New(rand.NewPCG(2363, uint64(tc.qt)))
			values := make([]float32, k*n)
			for i := range values {
				values[i] = rng.Float32() - 0.5
			}
			raw, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{n, k}, values), tc.qt)
			if err != nil {
				t.Fatal(err)
			}
			matrix, err := gguf.Dequantize(raw, tc.qt, n*k)
			if err != nil {
				t.Fatal(err)
			}
			tensor.RoundToHalfF32(values, matrix.Storage().F32(), tensor.F16)
			w, err := uploadResident(raw, uint32(tc.qt), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			const maxRows = 1024
			input := make([]float32, maxRows*k)
			for i := range maxRows {
				input[i*k+k-1-i*37%k] = 0.7331
			}
			x, err := NewDeviceBufferF32(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			tensor.RoundToHalfF32(input, input, tensor.F16)
			for _, rows := range []int{33, 64, 65, 81, 120, 128, 129, 257, 511, 512, 513, 1024} {
				t.Run(fmt.Sprint(rows), func(t *testing.T) {
					const guard = -1234567
					got := make([]float32, (rows+1)*n)
					for i := range got {
						got[i] = guard
					}
					out, err := NewDeviceBufferF32(got)
					if err != nil {
						t.Fatal(err)
					}
					defer out.Release()
					r, err := NewProfilingRecorder(8)
					if err != nil {
						t.Fatal(err)
					}
					defer r.Free()
					if err = r.QMatMulResident(x, w, out, rows); err != nil {
						t.Fatal(err)
					}
					if err = r.Finish(); err != nil {
						t.Fatal(err)
					}
					trace, err := r.Profile()
					if err != nil {
						t.Fatal(err)
					}
					if !slices.ContainsFunc(trace.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label }) {
						t.Fatalf("missing direct projection: %v", trace.Events)
					}
					if err = out.DownloadF32(got); err != nil {
						t.Fatal(err)
					}
					want := make([]float32, n)
					for i := range rows {
						h := k - 1 - i*37%k
						for j := range n {
							want[j] = input[i*k+h] * values[j*k+h]
						}
						tensor.RoundToHalfF32(want, want, tensor.F16)
						if !slices.Equal(got[i*n:(i+1)*n], want) {
							t.Fatalf("projection differs at row %d input %d", i, h)
						}
					}
					for _, v := range got[rows*n:] {
						if v != guard {
							t.Fatal("overwrote output guard")
						}
					}
				})
			}
		})
	}
}
