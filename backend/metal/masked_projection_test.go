//go:build darwin && cgo

package metal_test

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
)

func TestMaskedF32ProjectionMatchesSeparateScaling(t *testing.T) {
	requireMetalProfile(t)

	// Odd dimensions exercise all four pair states and the unpaired last row.
	const rows, inputs, outputs = 9, 1031, 25
	const sentinel = -1234567
	dev := metal.Backend{}
	raw := make([]byte, 0, inputs*outputs*4)
	for i := range inputs * outputs {
		value := float32((i*97)%201-100) / 512
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(value))
	}
	weights, err := dev.UploadDecodeWeight(raw, uint32(gguf.F32), outputs, inputs)
	if err != nil {
		t.Fatal(err)
	}
	defer weights.Close()
	input := make([]float32, rows*inputs)
	for i := range input {
		input[i] = float32((i*31)%89-44) / 256
	}
	x := profileBuffer(t, input)
	mask := make([]float32, rows*outputs)
	for i := range mask {
		mask[i] = [...]float32{0, 0, 0.5, -1.5, 2}[(i+i/outputs*2)%5]
	}
	scales := profileBuffer(t, mask)
	want := make([]float32, rows*outputs)
	dense := profileBuffer(t, want)
	rec, err := dev.NewDecodeRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := rec.QMatMulResident(x, weights, dense, rows); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := dense.DownloadF32(want); err != nil {
		t.Fatal(err)
	}

	got := make([]float32, len(want)+1)
	for i := range got {
		got[i] = sentinel
	}
	out := profileBuffer(t, got)
	var profile backend.RecorderProfile
	masked, err := dev.NewDecodeProfilingRecorder(4, &profile)
	if err != nil {
		t.Fatal(err)
	}
	defer masked.Free()
	project := masked.(interface {
		MaskedF32Projection(gpudecode.Buffer, gpudecode.Weight, gpudecode.Buffer, gpudecode.Buffer, int) (bool, error)
	})
	ok, err := project.MaskedF32Projection(x, weights, scales, out, rows)
	if err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Skip("device does not support the masked projection")
	}
	if err := masked.Finish(); err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
		return event.Label == "qmatmul.f32.masked"
	}) {
		t.Fatalf("masked projection missing from trace: %v", profile.Events)
	}
	if err := out.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, value := range want {
		expected := value * mask[i]
		if got[i] != expected {
			t.Fatalf("row %d column %d: masked projection = %g, separate scaling = %g", i/outputs, i%outputs, got[i], expected)
		}
	}
	if got[len(want)] != sentinel {
		t.Fatal("masked projection wrote past the destination")
	}
}
