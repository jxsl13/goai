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
)

// Four-bit batches below 32 rows must keep full-precision activations and weights.
// Check every output against float64 accumulation, including the last
// partially populated tile and a guard row immediately beyond it.
func TestFourBitBatch(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, format := range []struct {
		typ    gguf.QuantType
		name   string
		upload func([]byte, int, int) (*ResidentQWeight, error)
	}{
		{gguf.IQ4_XS, "iq4_xs", UploadQWeightIQ4_XS},
		{gguf.IQ4_NL, "iq4_nl", UploadQWeightIQ4_NL},
		{gguf.Q4_1, "q4_1", UploadQWeightQ4_1},
	} {
		for _, shape := range []struct{ k, n int }{
			{2048, 512}, {2048, 992}, {2048, 1024}, {2304, 1056}, {2048, 2016}, {2048, 2048},
			{5632, 2048}, {2048, 4096}, {4096, 4096}, {2048, 4097}, {1024, 4096},
		} {
			k, n := shape.k, shape.n
			t.Run(fmt.Sprintf("%s/K%d_N%d", format.name, k, n), func(t *testing.T) {
				var raw []byte
				if format.typ == gguf.Q4_1 {
					rng := rand.New(rand.NewPCG(2363, 20))
					raw = make([]byte, (n+1)*k/32*20)
					for i := 0; i < len(raw); i += 20 {
						binary.LittleEndian.PutUint16(raw[i:], 0x2000+uint16(rng.IntN(1024)))
						binary.LittleEndian.PutUint16(raw[i+2:], 0xac00+uint16(rng.IntN(1024)))
						for j := 4; j < 20; j++ {
							raw[i+j] = byte(rng.Uint32())
						}
					}
				} else {
					raw = iq4Blocks(format.typ, n+1, k)
				}
				weight, err := format.upload(raw, n+1, k)
				if err != nil {
					t.Fatal(err)
				}
				defer weight.Close()
				// Skip whole blocks while retaining four-byte alignment.
				weight.n = n
				switch format.typ {
				case gguf.IQ4_XS:
					weight.offset = 136
				case gguf.IQ4_NL:
					weight.offset = 36
				case gguf.Q4_1:
					weight.offset = 20
				}
				decoded, err := gguf.Dequantize(raw[weight.offset:][:len(raw)/(n+1)*n], format.typ, n*k)
				if err != nil {
					t.Fatal(err)
				}
				checkQuantBatch(t, k, n, weight, decoded.Storage().F32(), "qmatmul."+format.name+".batch")
			})
		}
	}
}

func TestLowKBatch(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, format := range []struct {
		typ  gguf.QuantType
		name string
		size int
	}{{gguf.Q2_K, "q2_k", 84}, {gguf.Q3_K, "q3_k", 110}} {
		for _, shape := range []struct{ k, n int }{
			{2048, 512}, {2048, 1024},
			// Cover both sides of the token and output sharing thresholds.
			{2048, 2016}, {2048, 2048}, {5632, 2048}, {2048, 4064}, {2048, 4096},
			{2048, 5632}, {2304, 1056}, {2048, 4097}, {1024, 4096},
		} {
			k, n := shape.k, shape.n
			t.Run(fmt.Sprintf("%s/K%d_N%d", format.name, k, n), func(t *testing.T) {
				// Randomize all bit planes and scale codes. Keep half factors finite.
				rng := rand.New(rand.NewPCG(uint64(format.typ), 2363))
				raw := make([]byte, (n+1)*k/256*format.size)
				for i := range raw {
					raw[i] = byte(rng.Uint32())
				}
				for end := format.size; end <= len(raw); end += format.size {
					binary.LittleEndian.PutUint16(raw[end-2:], 0x1800+uint16(rng.IntN(1024)))
					if format.typ == gguf.Q2_K {
						binary.LittleEndian.PutUint16(raw[end-4:], 0x1800+uint16(rng.IntN(1024)))
					}
				}
				weight, err := uploadResident(raw, uint32(format.typ), n+1, k)
				if err != nil {
					t.Fatal(err)
				}
				defer weight.Close()
				weight.n = n
				weight.offset = 84
				if format.typ == gguf.Q3_K {
					weight.offset = 220 // Two 110-byte blocks for four-byte alignment.
				}
				decoded, err := gguf.Dequantize(raw[weight.offset:][:n*k/256*format.size], format.typ, n*k)
				if err != nil {
					t.Fatal(err)
				}
				checkQuantBatch(t, k, n, weight, decoded.Storage().F32(), "qmatmul."+format.name+".batch")
			})
		}
	}
}

func TestLegacyQ5FloatBatch(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, format := range []struct {
		typ   gguf.QuantType
		name  string
		bytes int
	}{{gguf.Q5_0, "q5_0", 22}, {gguf.Q5_1, "q5_1", 24}} {
		for _, shape := range []struct{ k, n int }{
			{480, 256}, {512, 256}, {1152, 1024}, {1152, 1055}, {544, 4096},
		} {
			k, n := shape.k, shape.n
			t.Run(fmt.Sprintf("%s/K%d_N%d", format.name, k, n), func(t *testing.T) {
				// Randomize the nibbles and fifth-bit mask independently.
				// An odd block count alternates Q5_0 row alignment.
				rng := rand.New(rand.NewPCG(uint64(format.typ), 2363))
				raw := make([]byte, (n+1)*(k/32)*format.bytes)
				for i := range raw {
					raw[i] = byte(rng.Uint32())
				}
				for i := 0; i < len(raw); i += format.bytes {
					binary.LittleEndian.PutUint16(raw[i:], 0x2000+uint16(rng.IntN(1024)))
					if format.typ == gguf.Q5_1 {
						binary.LittleEndian.PutUint16(raw[i+2:], 0xac00+uint16(rng.IntN(1024)))
					}
				}
				weight, err := uploadResident(raw, uint32(format.typ), n+1, k)
				if err != nil {
					t.Fatal(err)
				}
				defer weight.Close()
				weight.n = n
				weight.offset = 44 // two Q5_0 blocks
				if format.typ == gguf.Q5_1 {
					weight.offset = 48
				}
				decoded, err := gguf.Dequantize(raw[weight.offset:][:n*(k/32)*format.bytes], format.typ, n*k)
				if err != nil {
					t.Fatal(err)
				}
				checkQuantBatch(t, k, n, weight, decoded.Storage().F32(), "qmatmul."+format.name+".batch")
			})
		}
	}
}

func TestKQuantFloatGrid(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, format := range []struct {
		qt    uint32
		label string
	}{{qtQ4_K, "qmatmul.q4_k.matrix"}, {qtQ6_K, "qmatmul.q6_k.matrix"}} {
		for _, shape := range []struct{ k, n int }{
			{768, 1024}, {1024, 1023}, {1024, 1152}, {2048, 1025}, {6912, 1152},
		} {
			k, n := shape.k, shape.n
			t.Run(fmt.Sprintf("%s/K%d_N%d", format.label, k, n), func(t *testing.T) {
				raw := mixedQGroupRaw(format.qt, n, k, 29)
				w, err := uploadResident(raw, format.qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				defer w.Close()
				decoded, err := gguf.Dequantize(raw, gguf.QuantType(format.qt), n*k)
				if err != nil {
					t.Fatal(err)
				}
				checkQuantBatch(t, k, n, w, decoded.Storage().F32(), format.label)
			})
		}
	}
}

func checkQuantBatch(t *testing.T, k, n int, weight *ResidentQWeight, w []float32, label string) {
	legacy := weight.qt == qtQ5_0 || weight.qt == qtQ5_1
	grid := weight.qt == qtQ4_K || weight.qt == qtQ6_K
	counts := []int{2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 31}
	if legacy {
		counts = append(counts, 32, 33, 65)
		if k == 512 && n == 256 {
			counts = append(counts, 1024, 1025)
		}
	}
	if grid {
		// Alternate the old single-tile and new multi-tile routes to
		// exercise the shared pipeline in either order.
		counts = []int{9, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33}
	}
	rows := counts[len(counts)-1]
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
	for _, m := range counts {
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
			if err := rec.recordResidentProjection(x, weight, out, m, false, !legacy && !grid); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			prof, err := rec.Profile()
			if err != nil {
				t.Fatal(err)
			}
			batch := slices.ContainsFunc(prof.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == label })
			eligible := n >= 2048 || n >= 1024 && m >= 3 || m >= 5
			switch weight.qt {
			case qtIQ4_XS:
				if m == 2 && k >= 2048 && n >= 2048 && n%32 == 0 {
					eligible = false
					if !slices.ContainsFunc(prof.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.iq4_xs.pair" }) {
						t.Fatalf("missing paired projection: %v", prof.Events)
					}
				}
			case qtQ4_1:
				eligible = n >= 4096 || m >= 5
			case qtQ2_K:
				eligible = m >= 3 || n >= 5632
			case qtQ3_K:
				eligible = m >= 3 || n >= 1024
			}
			expected := k >= 2048 && n%32 == 0 && eligible
			if legacy {
				expected = k >= 512 && n >= 256 && n%32 == 0 && m >= 4 && m <= 1024
			}
			if grid {
				expected = n >= 1024 && (m == 8 && k >= 2048 || m >= 9 && m <= 32 && k >= 1024)
			}
			if batch != expected {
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

// One extra output forces the flat Q8 grid without changing any input,
// weight or reduction in the shared columns.
func TestNarrowQ8FloatGrid(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	const k, n = 1152, 264
	rng := rand.New(rand.NewPCG(2363, 8))
	raw := make([]byte, (n+1)*(k/32)*34)
	for i := range raw {
		raw[i] = byte(rng.Uint32())
	}
	for i := 0; i < len(raw); i += 34 {
		binary.LittleEndian.PutUint16(raw[i:], 0x2000+uint16(rng.IntN(1024)))
	}
	input := make([]float32, 1025*k)
	for i := range input {
		input[i] = rng.Float32() - 0.5
	}
	x, err := NewDeviceBufferF32(input)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	for _, rows := range []int{64, 65, 127, 513, 1024, 1025} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			project := func(width int) []float32 {
				t.Helper()
				w, err := UploadQWeightQ8_0(raw[:width*(k/32)*34], width, k)
				if err != nil {
					t.Fatal(err)
				}
				defer w.Close()
				values := make([]float32, rows*width+1)
				values[rows*width] = -1234567
				out, err := NewDeviceBufferF32(values)
				if err != nil {
					t.Fatal(err)
				}
				defer out.Release()
				rec, err := NewProfilingRecorder(8)
				if err != nil {
					t.Fatal(err)
				}
				defer rec.Free()
				if err := rec.recordResidentProjection(x, w, out, rows, false, false); err != nil {
					t.Fatal(err)
				}
				if err := rec.Finish(); err != nil {
					t.Fatal(err)
				}
				trace, err := rec.Profile()
				if err != nil {
					t.Fatal(err)
				}
				narrow := slices.ContainsFunc(trace.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == "qmatmul.q8_0.narrow" })
				if narrow != (width == n && rows > 64 && rows <= 1024) {
					t.Fatalf("unexpected dispatch at width %d: %v", width, trace.Events)
				}
				if err := out.DownloadF32(values); err != nil {
					t.Fatal(err)
				}
				if values[rows*width] != -1234567 {
					t.Fatal("overwrote output guard")
				}
				return values
			}
			got, want := project(n), project(n+1)
			for i := range rows {
				if !slices.Equal(got[i*n:][:n], want[i*(n+1):][:n]) {
					t.Fatalf("row %d differs from flat grid", i)
				}
			}
		})
	}
}
