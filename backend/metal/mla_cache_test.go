//go:build darwin && cgo

package metal

import (
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/tensor"
)

func TestPrepareMLACacheMatchesSeparateOperations(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, tc := range []struct{ rows, heads, nope, rope, value, rank int }{
		{3, 5, 7, 14, 9, 13},
		{1, 16, 128, 64, 128, 512},
	} {
		t.Run(fmt.Sprintf("%dx%d", tc.rows, tc.heads), func(t *testing.T) {
			const pos int = 2
			const posDiv float32 = 1.25
			qkWidth, kvWidth := tc.nope+tc.rope, tc.nope+tc.value
			qStride, vStride := tc.heads*qkWidth, tc.heads*tc.value
			compressedStride := tc.rank + tc.rope
			cacheRows := pos + tc.rows + 1
			host := func(count int, seed uint64) []float32 {
				return bench.RandF32(tensor.Shape{count}, seed).Storage().F32()
			}
			check := func(err error) {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
			}
			buffer := func(values []float32) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF32(values)
				check(err)
				t.Cleanup(b.Release)
				return b
			}
			read := func(b *DeviceBuffer, count int) []float32 {
				t.Helper()
				values := make([]float32, count)
				check(b.DownloadF32(values))
				return values
			}
			q := host(tc.rows*qStride, 11)
			compressed := host(tc.rows*compressedStride, 13)
			inv := host(tc.rope/2, 19)
			keys := host(cacheRows*qStride, 23)
			values := host(cacheRows*vStride, 29)
			kv := buffer(host(tc.rows*tc.heads*kvWidth, 31))
			frequencies := buffer(inv)

			controlQ, controlComp := buffer(q), buffer(compressed)
			controlK, controlV := buffer(keys), buffer(values)
			control, err := NewRecorder()
			check(err)
			defer control.Free()
			check(control.RoPEAt(controlComp, frequencies, controlComp, tc.rank, tc.rows, compressedStride, 1, tc.rope, tc.rope/2, pos, posDiv))
			for h := range tc.heads {
				check(control.RoPEAt(controlQ, frequencies, controlQ, h*qkWidth+tc.nope, tc.rows, qStride, 1, tc.rope, tc.rope/2, pos, posDiv))
				check(control.Copy2D(kv, h*kvWidth, tc.heads*kvWidth, controlK, pos*qStride+h*qkWidth, qStride, tc.rows, tc.nope))
				check(control.Copy2D(controlComp, tc.rank, compressedStride, controlK, pos*qStride+h*qkWidth+tc.nope, qStride, tc.rows, tc.rope))
				check(control.Copy2D(kv, h*kvWidth+tc.nope, tc.heads*kvWidth, controlV, pos*vStride+h*tc.value, vStride, tc.rows, tc.value))
			}
			check(control.Finish())

			fusedQ, fusedComp := buffer(q), buffer(compressed)
			fusedK, fusedV := buffer(keys), buffer(values)
			fused, err := NewRecorder()
			check(err)
			defer fused.Free()
			check(fused.prepareMLACache(fusedQ, fusedComp, kv, frequencies, fusedK, fusedV,
				tc.rows, tc.heads, tc.nope, tc.rope, tc.value, tc.rank, pos, posDiv))
			check(fused.Finish())

			for _, result := range []struct {
				name      string
				want, got *DeviceBuffer
				count     int
			}{
				{"query", controlQ, fusedQ, len(q)},
				{"key cache", controlK, fusedK, len(keys)},
				{"value cache", controlV, fusedV, len(values)},
			} {
				want, got := read(result.want, result.count), read(result.got, result.count)
				if !slices.Equal(want, got) {
					for i, value := range want {
						if got[i] != value {
							t.Fatalf("%s[%d]: fused %g, separate %g", result.name, i, got[i], value)
						}
					}
				}
			}
			if !slices.Equal(compressed, read(fusedComp, len(compressed))) {
				t.Fatal("fused preparation changed the compressed projection")
			}
		})
	}
}
