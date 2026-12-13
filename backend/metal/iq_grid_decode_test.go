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
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedIQGridDecode(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const k, n = 768, 257
	device := metal.Backend{}
	for _, format := range []struct {
		qt        gguf.QuantType
		synthetic func(n, k, seed int) []byte
	}{
		{gguf.IQ1_S, syntheticIQ1S}, {gguf.IQ1_M, syntheticIQ1M},
		{gguf.IQ2_XXS, syntheticIQ2XXS}, {gguf.IQ2_XS, syntheticIQ2XS}, {gguf.IQ2_S, syntheticIQ2S},
		{gguf.IQ3_XXS, syntheticIQ3XXS}, {gguf.IQ3_S, syntheticIQ3S},
	} {
		t.Run(fmt.Sprint(format.qt), func(t *testing.T) {
			const name = "output.weight"
			raw := format.synthetic(n, k, 73)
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
			want, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, input), raw, format.qt, n, k)
			if err != nil {
				t.Fatal(err)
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
			var profile backend.RecorderProfile
			r, err := device.NewDecodeProfilingRecorder(8, &profile)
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
			if strings.HasPrefix(metal.DeviceName(), "Apple M2") && !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
				return event.Label == "qmatmul.iq.grid"
			}) {
				t.Fatalf("packed grid decode was not recorded: %+v", profile.Events)
			}
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			if got[n] != guard {
				t.Fatal("projection wrote past the output rows")
			}
			for i, reference := range want.Storage().F32() {
				delta := math.Abs(float64(got[i] - reference))
				if !(delta <= 1e-4*max(1, math.Abs(float64(reference)))) {
					t.Fatalf("result[%d] = %g, CPU = %g", i, got[i], reference)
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
