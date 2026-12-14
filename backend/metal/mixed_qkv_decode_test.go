//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestMixedQKVDecodeExact(t *testing.T) {
	if !Available() || !strings.HasPrefix(DeviceName(), "Apple M2") {
		t.Skip("requires M2 Metal")
	}
	const k = 256
	ns := [3]int{512, 32, 64}
	weights := uploadMixedQGroupWeights(t, k, ns)
	group, err := NewResidentQGroup(weights[0], weights[1], weights[2])
	if err != nil {
		t.Fatal(err)
	}
	defer group.Close()
	if !group.SupportsSingleToken() {
		t.Fatal("mixed QKV decode pipeline unavailable")
	}
	push := func(values []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(values)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	input, biasValues := make([]float32, k), make([]float32, group.n)
	for i := range input {
		input[i] = float32(math.Sin(float64(i)*0.073)) * 0.125
	}
	for i := range biasValues {
		biasValues[i] = float32(math.Cos(float64(i)*0.12)) * 0.5
	}
	original, x, bias := push(input), push(make([]float32, k)), push(biasValues)
	out := push(make([]float32, group.n))
	r, err := NewConcurrentRecorder()
	must(err)
	defer r.Free()
	must(r.Copy2D(original, 0, k, x, 0, k, 1, k))
	must(r.Barrier())
	must(r.QMatMulResidentGroup(x, group, out, 1))
	must(r.Barrier())
	must(r.AddBias(out, bias, out, 1, group.n))
	var reference [3]*DeviceBuffer
	for i, w := range weights {
		reference[i] = push(make([]float32, ns[i]))
		must(r.QMatMulResident(original, w, reference[i], 1))
	}
	must(r.Finish())
	if group.ready.Load() != 0 {
		t.Fatal("single-token projection populated expansion state")
	}
	got, want := make([]float32, group.n), make([]float32, group.n)
	must(out.DownloadF32(got))
	offset := 0
	for i, n := range ns {
		must(reference[i].DownloadF32(want[offset : offset+n]))
		offset += n
	}
	for i := range want {
		want[i] += biasValues[i]
	}
	if !slices.Equal(got, want) {
		t.Fatal("mixed QKV projection and bias differ from separate projections")
	}
}
