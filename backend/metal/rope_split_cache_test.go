//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

func TestRoPEPairSplitF16KV(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, hd := range []int{8, 64, 96, 128, 256} {
		t.Run(fmt.Sprint(hd), func(t *testing.T) {
			alloc := func(data []float32) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF32(data)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			halfBuffer := func(n int) *DeviceBuffer {
				t.Helper()
				b, err := NewDeviceBufferF16Zeros(n)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(b.Release)
				return b
			}
			const rows, hq, hk = 5, 4, 1
			const cacheOff = 3
			qDim, kvDim := hq*hd, hk*hd
			offQ, offK, vOff := 1, 1+qDim, 1+qDim+kvDim
			stride := vOff + kvDim + 2
			src := make([]float32, rows*stride)
			for i := range src {
				src[i] = float32(math.Sin(float64(i) * 0.17))
			}
			src[vOff], src[vOff+1], src[vOff+2] = 1+1.0/2048, 1+3.0/2048, math.Float32frombits(1<<31)
			freq := make([]float32, hd/2)
			for j := range freq {
				freq[j] = float32(math.Pow(10000, -float64(j)/float64(hd/2)))
			}
			qkv, inv := alloc(src), alloc(freq)
			sizes := []int{rows * qDim, rows * kvDim, rows * kvDim}
			var want, got [3]*DeviceBuffer
			for i, n := range sizes {
				a := make([]float32, n+3)
				for j := range a {
					a[j] = -33
				}
				want[i], got[i] = alloc(a), alloc(a)
			}
			cacheSize := cacheOff + rows*kvDim + 7
			kref, vref := halfBuffer(cacheSize), halfBuffer(cacheSize)
			knew, vnew := halfBuffer(cacheSize), halfBuffer(cacheSize)
			ref, err := NewRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Free()
			if err := ref.RoPEPairSplit(qkv, inv, want[0], want[1], want[2], rows, stride, hq, offQ, hk, offK, hd, hd/2, vOff, kvDim, 17, 1.25); err != nil {
				t.Fatal(err)
			}
			if err := ref.Copy2DF32ToF16Pair(want[1], 0, kvDim, want[2], 0, kvDim, kref, cacheOff, kvDim, vref, cacheOff, kvDim, rows, kvDim); err != nil {
				t.Fatal(err)
			}
			if err := ref.Finish(); err != nil {
				t.Fatal(err)
			}
			rec, err := NewConcurrentRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer rec.Free()
			run := func(kc, vc *DeviceBuffer, off int) error {
				return rec.RoPEPairSplitF16KV(qkv, inv, got[0], got[1], got[2], kc, vc, rows, stride, hq, offQ, hk, offK, hd, hd/2, vOff, kvDim, 17, off, 1.25)
			}
			if err := run(knew, vnew, cacheOff); err != nil {
				t.Fatal(err)
			}
			if err := rec.Barrier(); err != nil {
				t.Fatal(err)
			}
			if err := run(knew, vnew, cacheOff); err != nil {
				t.Fatal(err)
			}
			if err := run(knew, vnew, cacheOff+8); err == nil {
				t.Fatal("accepted a cache write past the end")
			}
			if err := run(knew, nil, cacheOff); err == nil {
				t.Fatal("accepted a missing value cache")
			}
			if err := rec.Finish(); err != nil {
				t.Fatal(err)
			}
			for i, n := range sizes {
				a, b := make([]float32, n+3), make([]float32, n+3)
				if err := got[i].DownloadF32(a); err != nil {
					t.Fatal(err)
				}
				if err := want[i].DownloadF32(b); err != nil {
					t.Fatal(err)
				}
				for j := range a {
					if math.Float32bits(a[j]) != math.Float32bits(b[j]) {
						t.Fatalf("float output %d element %d: got %g, want %g", i, j, a[j], b[j])
					}
				}
			}
			for i, pair := range [][2]*DeviceBuffer{{knew, kref}, {vnew, vref}} {
				a, b := make([]uint16, cacheSize), make([]uint16, cacheSize)
				if err := pair[0].downloadF16Bits(a); err != nil {
					t.Fatal(err)
				}
				if err := pair[1].downloadF16Bits(b); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(a, b) {
					t.Fatalf("cache %d differs from split plus conversion", i)
				}
			}
		})
	}
}
