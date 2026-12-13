//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestPackedBidirectionalAttention(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	for _, headDim := range []int{32, 64} {
		const heads, prefix, rows = 4, 33, 65
		width := heads * headDim
		size := (prefix + rows) * width
		data := [3][]float32{}
		for j := range data {
			data[j] = make([]float32, size)
			for i := range data[j] {
				data[j][i] = float32(math.Sin(float64(i*7+j*11)) * 0.3)
			}
		}
		dev := Backend{}
		r, err := dev.NewDecodeRecorder()
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		packed := r.(decodeRecorder)
		buffers := [8]*DeviceBuffer{}
		for i, contents := range [][]float32{
			data[0], data[1], data[2], make([]float32, size),
			data[0][prefix*width:], data[1][prefix*width:], data[2][prefix*width:], make([]float32, rows*width),
		} {
			buffer, err := dev.NewDecodeBuffer(contents)
			if err != nil {
				t.Fatal(err)
			}
			defer buffer.Release()
			buffers[i] = buffer.(*DeviceBuffer)
		}
		scale := float32(1 / math.Sqrt(float64(headDim)))
		if err := packed.MHASequence(buffers[0], buffers[1], buffers[2], buffers[3], prefix*width, rows, heads, headDim, scale); err != nil {
			t.Fatal(err)
		}
		if err := r.MHA(buffers[4], buffers[5], buffers[6], buffers[7], rows, rows, width, heads, heads, headDim, 0, 0, scale); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
		got, want := make([]float32, size), make([]float32, rows*width)
		if err := buffers[3].DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		if err := buffers[7].DownloadF32(want); err != nil {
			t.Fatal(err)
		}
		for i, x := range got[:prefix*width] {
			if x != 0 {
				t.Fatalf("width %d: unrelated output %d changed to %g", headDim, i, x)
			}
		}
		for i, r := range want {
			x := got[prefix*width+i]
			if delta := math.Abs(float64(x - r)); math.IsNaN(delta) || delta > 1e-6 {
				t.Fatalf("width %d: output %d, got %g want %g", headDim, i, x, r)
			}
		}
	}
}
