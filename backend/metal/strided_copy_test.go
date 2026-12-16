//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func stridedBuffer(t *testing.T, data []float32) *DeviceBuffer {
	t.Helper()
	buf, err := NewDeviceBufferF32(data)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(buf.Release)
	return buf
}

func TestCopy2DBands(t *testing.T) {
	if DeviceName() != "Apple M2 Pro" || !RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro profiling")
	}
	for _, tc := range []struct {
		rows, width, offset int
		label               string
	}{
		{31, 256, 4, "copy2d"}, {32, 128, 4, "copy2d.bands"},
		{33, 132, 4, "copy2d.bands"}, {272, 256, 4, "copy2d.bands"},
		{35, 1024, 4, "copy2d.bands"}, {35, 1028, 4, "copy2d"},
		{33, 256, 1, "copy2d"}, {33, 127, 4, "copy2d"},
	} {
		t.Run(fmt.Sprintf("%dx%d/off%d", tc.rows, tc.width, tc.offset), func(t *testing.T) {
			srcStride, dstStride := tc.width*2, tc.width+12
			src := make([]float32, srcStride*tc.rows)
			dst := make([]float32, dstStride*tc.rows)
			for i := range src {
				src[i] = math.Float32frombits(uint32(i) * 2654435761)
			}
			src[tc.offset] = math.Float32frombits(0x7fc01234)
			src[tc.offset+1] = math.Float32frombits(0x80000000)
			for i := range dst {
				dst[i] = -123
			}
			x, y := stridedBuffer(t, src), stridedBuffer(t, dst)
			r, err := NewProfilingRecorder(4)
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if err := r.Copy2D(x, tc.offset, srcStride, y, 8, dstStride, tc.rows, tc.width); err != nil {
				t.Fatal(err)
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			profile, err := r.Profile()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.ContainsFunc(profile.Events, func(e backend.RecorderProfileEvent) bool { return e.Label == tc.label }) {
				t.Fatalf("expected %s, got %v", tc.label, profile.Events)
			}
			for row := range tc.rows {
				start := row*srcStride + tc.offset
				copy(dst[row*dstStride+8:], src[start:start+tc.width])
			}
			got := make([]float32, len(dst))
			if err := y.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(dst[i]) {
					t.Fatalf("index %d got %08x, want %08x", i, math.Float32bits(v), math.Float32bits(dst[i]))
				}
			}
		})
	}
}

// A single group uses the general reduction as a reference. Surround the
// strided copy with dependent dispatches on the same concurrent encoder.
func TestCopy2DConcurrentRMSNorm(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const rows, dim = 33, 4096
	data := make([]float32, rows*dim)
	gain := make([]float32, dim)
	for i := range data {
		data[i] = float32(math.Sin(float64(i) * .07))
	}
	for i := range gain {
		gain[i] = float32(i%19+1) / 13
	}
	x, g := stridedBuffer(t, data), stridedBuffer(t, gain)
	ref := stridedBuffer(t, make([]float32, len(data)))
	normal, err := NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer normal.Free()
	if err := (decodeRecorder{normal}).GroupedRMSNorm(x, g, ref, rows, dim, 1, 1e-5); err != nil {
		t.Fatal(err)
	}
	if err := normal.Finish(); err != nil {
		t.Fatal(err)
	}
	if err := ref.DownloadF32(data); err != nil {
		t.Fatal(err)
	}

	defer SetConcurrentDecodeRecorder(SetConcurrentDecodeRecorder(true))
	r, err := NewConcurrentRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	const width = 256
	y := stridedBuffer(t, make([]float32, rows*width))
	if err := r.RMSNorm(x, g, x, rows, dim, 1e-5); err != nil {
		t.Fatal(err)
	}
	if err := r.Copy2D(x, width, dim, y, 0, width, rows, width); err != nil {
		t.Fatal(err)
	}
	if err := r.BinaryN(y, y, y, 0, rows*width); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, rows*width)
	if err := y.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, v := range got {
		want := 2 * data[(i/width)*dim+width+i%width]
		if v != want {
			t.Fatalf("index %d got %g, want %g", i, v, want)
		}
	}
}
