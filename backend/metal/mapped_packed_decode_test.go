//go:build darwin && cgo

package metal_test

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedGridAndFourBitDecode(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, n := range []int{256, 257, 4097} {
		t.Run(fmt.Sprint(n), func(t *testing.T) { testMappedGridAndFourBitDecode(t, n, 768) })
	}
}

func TestMappedWideIQ2SDecode(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, shape := range [][2]int{{2048, 2048}, {2048, 5633}, {4096, 4096}, {4096, 4097}} {
		k, n := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", k, n), func(t *testing.T) { testMappedGridAndFourBitDecode(t, n, k) })
	}
}

func TestMappedWideIQ1TailDecode(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	// Exercise the compact and wide IQ1 pipelines in the same process so a
	// cache key that omits the row count cannot pass by compiling first.
	for _, n := range []int{32769, 49153, 65537} {
		t.Run(fmt.Sprint(n), func(t *testing.T) { testMappedGridAndFourBitDecode(t, n, 4096) })
	}
}

func testMappedGridAndFourBitDecode(t *testing.T, n, k int) {
	t.Helper()
	device := metal.Backend{}
	var sampledRows []int
	if n >= 32768 {
		// Check both sides of a complete tile boundary and the single tail.
		sampledRows = []int{0, 127, 128, 255, 256, n - 2, n - 1}
	}
	for _, format := range []struct {
		qt        gguf.QuantType
		synthetic func(n, k, seed int) []byte
		label     string
	}{
		{gguf.IQ1_S, syntheticIQ1S, "qmatmul.iq.grid"}, {gguf.IQ1_M, syntheticIQ1M, "qmatmul.iq.grid"},
		{gguf.IQ2_XXS, syntheticIQ2XXS, "qmatmul.iq.grid"}, {gguf.IQ2_XS, syntheticIQ2XS, "qmatmul.iq.grid"},
		{gguf.IQ2_S, syntheticIQ2S, "qmatmul.iq.grid"}, {gguf.IQ3_XXS, syntheticIQ3XXS, "qmatmul.iq.grid"},
		{gguf.IQ3_S, syntheticIQ3S, "qmatmul.iq.grid"},
		{gguf.Q4_1, nil, "qmatmul.q4_1.packed"},
		{gguf.IQ4_NL, syntheticIQ4NL, "qmatmul.iq4_nl.packed"},
		{gguf.IQ4_XS, syntheticIQ4XS, "qmatmul.iq4_xs.packed"},
	} {
		if n == 256 && format.label != "qmatmul.iq.grid" {
			continue
		}
		if len(sampledRows) != 0 {
			if format.qt != gguf.IQ1_S && format.qt != gguf.IQ1_M {
				continue
			}
		} else if k != 768 && format.qt != gguf.IQ2_S {
			continue
		}
		if k == 768 && n == 4097 && format.qt != gguf.IQ1_S && format.qt != gguf.IQ1_M {
			continue
		}
		t.Run(fmt.Sprint(format.qt), func(t *testing.T) {
			const name = "output.weight"
			var raw []byte
			if format.synthetic != nil {
				raw = format.synthetic(n, k, 73)
				if len(sampledRows) != 0 {
					// Give the tail distinct weights so a bad buffer offset is visible.
					tail := format.synthetic(1, k, 193)
					copy(raw[len(raw)-len(tail):], tail)
				}
			} else {
				weights := tensor.FromFloat64(tensor.Shape{n, k}, qmRand(n*k, 17))
				var err error
				raw, err = gguf.Quantize(weights, format.qt)
				if err != nil {
					t.Fatal(err)
				}
			}
			model := mappedProjectionFixture(t, name, raw, format.qt, n, k)
			defer model.Close()
			w, err := device.MapDecodeWeight(model, name)
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()

			input := make([]float32, k)
			for i, value := range qmRand(k, 1207) {
				input[i] = float32(value)
			}
			var want []float32
			if format.label == "qmatmul.iq.grid" {
				packed, count := raw, n
				if len(sampledRows) != 0 {
					rowBytes := len(raw) / n
					count = len(sampledRows)
					packed = make([]byte, 0, count*rowBytes)
					for _, row := range sampledRows {
						packed = append(packed, raw[row*rowBytes:][:rowBytes]...)
					}
				}
				weights, err := gguf.Dequantize(packed, format.qt, count*k)
				if err != nil {
					t.Fatal(err)
				}
				data := weights.Storage().F32()
				want = make([]float32, count)
				for row := range count {
					var total float64
					for col, v := range data[row*k : (row+1)*k] {
						total += float64(input[col]) * float64(v)
					}
					want[row] = float32(total)
				}
			} else {
				output, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, input), raw, format.qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				want = output.Storage().F32()
			}
			x, err := device.NewDecodeBuffer(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			got := make([]float32, n+1)
			const guard = -12345
			got[n] = guard
			out, err := device.NewDecodeBuffer(got)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			var r gpudecode.Recorder
			var profile backend.RecorderProfile
			profiled := metal.RecorderProfilingAvailable()
			if profiled {
				r, err = device.NewDecodeProfilingRecorder(8, &profile)
			} else {
				r, err = device.NewDecodeRecorder()
			}
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err := r.QMatMulResident(x, w, out, 1); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			if profiled && strings.HasPrefix(metal.DeviceName(), "Apple M2") && !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == format.label
			}) {
				t.Fatalf("expected %s, got %+v", format.label, profile.Events)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			if got[n] != guard {
				t.Fatal("projection wrote past the output rows")
			}
			for i, reference := range want {
				row := i
				if len(sampledRows) != 0 {
					row = sampledRows[i]
				}
				delta := math.Abs(float64(got[row] - reference))
				if !(delta <= 1e-4*max(1, math.Abs(float64(reference)))) {
					t.Fatalf("result[%d] = %g, CPU = %g", row, got[row], reference)
				}
			}
		})
	}
}

// mappedProjectionFixture writes one packed tensor at a nonzero file offset.
func mappedProjectionFixture(t *testing.T, name string, raw []byte, qt gguf.QuantType, n, k int) *gguf.RawFileHandle {
	t.Helper()
	var file bytes.Buffer
	for _, value := range []any{
		uint32(0x46554747), uint32(3), uint64(1), uint64(0),
		uint64(len(name)), []byte(name), uint32(2), [2]uint64{uint64(k), uint64(n)}, uint32(qt), uint64(0),
	} {
		if err := binary.Write(&file, binary.LittleEndian, value); err != nil {
			t.Fatal(err)
		}
	}
	file.Write(make([]byte, -file.Len()&31))
	file.Write(raw)
	file.Write(make([]byte, -file.Len()&(os.Getpagesize()-1)))
	path := filepath.Join(t.TempDir(), "projection.gguf")
	if err := os.WriteFile(path, file.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	model, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	return model
}

func TestMappedTwoRowKQuantDecode(t *testing.T) {
	if !metal.Available() || metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires profiling on Apple M2 Pro")
	}
	const rows, n, k = 2, 1023, 4096
	const name = "output.weight"
	device := metal.Backend{}
	for _, format := range []struct {
		qt    gguf.QuantType
		raw   []byte
		label string
	}{
		{gguf.Q4_K, syntheticQ4K(n, k), "qmatmul.q4_k.paired"},
		{gguf.Q6_K, syntheticQ6K(n, k), "qmatmul.q6_k.paired"},
	} {
		t.Run(fmt.Sprint(format.qt), func(t *testing.T) {
			model := mappedProjectionFixture(t, name, format.raw, format.qt, n, k)
			defer model.Close()
			w, err := device.MapDecodeWeight(model, name)
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			input := make([]float32, rows*k)
			for i, v := range qmRand(len(input), 1928) {
				input[i] = float32(v)
			}
			expected, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, k}, input), format.raw, format.qt, n, k)
			if err != nil {
				t.Fatal(err)
			}
			x, err := device.NewDecodeBuffer(input)
			if err != nil {
				t.Fatal(err)
			}
			defer x.Release()
			actual := make([]float32, rows*n+1)
			const guard = -1928
			actual[rows*n] = guard
			out, err := device.NewDecodeBuffer(actual)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Release()
			var profile backend.RecorderProfile
			r, err := device.NewDecodeProfilingRecorder(8, &profile)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err := r.QMatMulResident(x, w, out, rows); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == format.label
			}) {
				t.Fatalf("expected %s, got %+v", format.label, profile.Events)
			}
			if err := out.DownloadF32(actual); err != nil {
				t.Fatal(err)
			}
			if actual[rows*n] != guard {
				t.Fatal("paired projection wrote past the output rows")
			}
			for i, want := range expected.Storage().F32() {
				if delta := math.Abs(float64(actual[i] - want)); !(delta <= 0.00015*max(1, math.Abs(float64(want)))) {
					t.Fatalf("result[%d] = %g, CPU = %g", i, actual[i], want)
				}
			}

			projected := slices.Clone(actual[:rows*n])
			for i := range projected {
				residual := float32(i%19-9) / 8
				actual[i] = residual
				projected[i] += residual
			}
			if err := out.UploadF32(actual); err != nil {
				t.Fatal(err)
			}
			var added backend.RecorderProfile
			acc, err := device.NewDecodeProfilingRecorder(8, &added)
			if err != nil {
				t.Fatal(err)
			}
			defer acc.Free()
			residual := acc.(interface {
				QMatMulResidentAcc(gpudecode.Buffer, gpudecode.Weight, gpudecode.Buffer, int) error
			})
			if err := residual.QMatMulResidentAcc(x, w, out, rows); err != nil {
				t.Fatal(err)
			}
			if err := acc.Finish(); err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(added.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == format.label+".acc"
			}) {
				t.Fatalf("expected %s.acc, got %+v", format.label, added.Events)
			}
			if err := out.DownloadF32(actual); err != nil {
				t.Fatal(err)
			}
			if actual[rows*n] != guard {
				t.Fatal("paired residual projection wrote past the output rows")
			}
			for i, want := range projected {
				if math.Float32bits(actual[i]) != math.Float32bits(want) {
					t.Fatalf("residual[%d] = %g, separate add = %g", i, actual[i], want)
				}
			}
		})
	}
}
