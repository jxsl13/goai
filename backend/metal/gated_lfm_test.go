//go:build darwin && cgo

package metal

import (
	"math"
	"slices"
	"testing"
)

func TestSigmoidHeadGateLayouts(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const width, heads = 7, 5
	buffer := func(x []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(x)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	r, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	rec := decodeRecorder{r}
	values := buffer(make([]float32, width*heads))
	weights := buffer(make([]float32, 2*width*heads-1))
	for _, stride := range []int{-1, 0, width - 1, 2 * width, math.MaxInt32} {
		if err := rec.SigmoidHeadGate(values, weights, width, heads, stride); err == nil {
			t.Fatalf("accepted invalid stride or short buffer for %d", stride)
		}
	}
	for _, stride := range []int{1, width, 2 * width, 2*width + 1} {
		in := make([]float32, (heads+1)*width)
		gates := make([]float32, heads*stride)
		for i := range in {
			in[i] = float32(i-17) / 8
		}
		for i := range gates {
			gates[i] = float32(i%19-9) / 3
		}
		values, weights := buffer(in), buffer(gates)
		r, err := NewRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		rec := decodeRecorder{r}
		if err := rec.SigmoidHeadGate(values, weights, width, heads, stride); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		got := make([]float32, len(in))
		if err := values.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, v := range got[:heads*width] {
			head := i / width
			index := head
			if stride != 1 {
				index = head*stride + stride - width + i%width
			}
			want := float64(in[i]) / (1 + math.Exp(-float64(gates[index])))
			if math.IsNaN(float64(v)) || math.Abs(float64(v)-want) > 1e-6 {
				t.Fatalf("stride %d value %d: got %g, want %g", stride, i, v, want)
			}
		}
		if !slices.Equal(got[heads*width:], in[heads*width:]) {
			t.Fatalf("stride %d overwrote inactive rows", stride)
		}
		after := make([]float32, len(gates))
		if err := weights.DownloadF32(after); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(after, gates) {
			t.Fatalf("stride %d changed the projection", stride)
		}
	}
}
