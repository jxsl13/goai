//go:build darwin && cgo

package metal

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
)

func TestVisionAttentionMatchesScalarMHA(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	const heads, dim = 2, 72
	const width = heads * dim
	for _, rows := range []int{32, 47, 64, 129, 513} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			buffer := func(seed int) *DeviceBuffer {
				values := make([]float32, rows*width)
				for i := range values {
					values[i] = float32(math.Sin(float64(i*seed+i%11) * 0.103))
				}
				b, err := NewDeviceBufferF32(values)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			q, k, v := buffer(3), buffer(5), buffer(7)
			got, want := buffer(9), buffer(11)
			rec, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			scale := float32(1 / math.Sqrt(dim))
			if err := (decodeRecorder{rec}).VisionAttention(q, k, v, got, rows, heads, dim, scale); err != nil {
				if errors.Is(err, backend.ErrQuantUnsupported) {
					t.Skip("matrix attention unavailable")
				}
				t.Fatal(err)
			}
			if err := rec.MHA(q, k, v, want, rows, rows, width, heads, heads, dim, 0, 0, scale); err != nil {
				t.Fatal(err)
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			x, y := make([]float32, rows*width), make([]float32, rows*width)
			if err := got.DownloadF32(x); err != nil {
				t.Fatal(err)
			}
			if err := want.DownloadF32(y); err != nil {
				t.Fatal(err)
			}
			for i, a := range x {
				if !(math.Abs(float64(a-y[i])) < 1e-5) {
					t.Fatalf("element %d: tiled %g, scalar %g", i, a, y[i])
				}
			}
		})
	}
}
