//go:build darwin && cgo

package metal

import (
	"errors"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestDecodeResourceScopePreservesErrorsAndPanics(t *testing.T) {
	dev := Backend{}
	want := errors.New("encoder result")
	if got := dev.WithDecodeResources(func() error { return want }); got != want {
		t.Fatalf("scope error = %v, want %v", got, want)
	}
	defer func() {
		if got := recover(); got != want {
			t.Fatalf("scope panic = %v, want %v", got, want)
		}
	}()
	_ = dev.WithDecodeResources(func() error { panic(want) })
}

// Check every word before the first GPU write, including a partial final
// page. Dirty the allocation before release to exercise repeated use.
func TestFreshMetalBuffersAreZero(t *testing.T) {
	if !Available() {
		t.Skip("requires Metal")
	}
	for _, width := range []int{2, 4} {
		for range 3 {
			buf, err := newZeroDeviceBuffer((2<<20)+2, width)
			if err != nil {
				t.Fatal(err)
			}
			// Read pairs of half values together. Both formats encode +0 as zero bits.
			words := buf.hostF32(buf.ByteLen() / 4)
			for i, v := range words {
				if math.Float32bits(v) != 0 {
					buf.Release()
					t.Fatalf("%d-byte elements, word %d: got %#x, want zero", width, i, math.Float32bits(v))
				}
			}
			for i := range words {
				words[i] = 1
			}
			buf.Release()
		}
	}
}

// A decoder can be built and closed within one long-running native scope.
// Its buffers must be reclaimable before the enclosing pool drains.
func TestZeroBufferReleaseWithinScope(t *testing.T) {
	if _, _, _, ok := MemoryBudget(); !ok {
		t.Skip("Metal memory accounting unavailable")
	}
	const size = 8 << 20
	var before, allocated, after int64
	err := (Backend{}).WithDecodeResources(func() error {
		_, before, _, _ = MemoryBudget()
		buf, err := NewDeviceBufferF16Zeros(size / 2)
		if err != nil {
			return err
		}
		_, allocated, _, _ = MemoryBudget()
		buf.Release()
		_, after, _, _ = MemoryBudget()
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if allocated-before < size || allocated-after < size {
		t.Fatalf("Metal bytes before=%d allocated=%d after release=%d", before, allocated, after)
	}
}

// Both upload paths take an interior pointer to Metal storage. Closing
// the weight must release that storage even while an outer pool is live.
func TestMLX4ReleaseWithinScope(t *testing.T) {
	if _, _, _, ok := MemoryBudget(); !ok {
		t.Skip("Metal memory accounting unavailable")
	}
	const dim, hidden = 2048, 1024
	const matrixBytes = dim * hidden / 64 * 36
	data := make([]byte, matrixBytes)
	dev := Backend{}
	for _, tc := range []struct {
		name   string
		size   int64
		upload func() (gpudecode.Weight, error)
	}{
		{"dense", matrixBytes, func() (gpudecode.Weight, error) { return uploadResident(data, qtMLX4, hidden, dim) }},
		{"experts", 6 * matrixBytes, func() (gpudecode.Weight, error) {
			expert := gpudecode.MoEExpert{Gate: data, Up: data, Down: data}
			return dev.UploadDecodeMoEExperts([]gpudecode.MoEExpert{expert, expert}, dim, hidden, qtMLX4, qtMLX4)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var before, allocated, after int64
			err := dev.WithDecodeResources(func() error {
				_, before, _, _ = MemoryBudget()
				w, err := tc.upload()
				if err != nil {
					return err
				}
				_, allocated, _, _ = MemoryBudget()
				if err := w.Close(); err != nil {
					return err
				}
				_, after, _, _ = MemoryBudget()
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
			if allocated-before < tc.size || allocated-after < tc.size {
				t.Fatalf("Metal bytes before=%d allocated=%d after close=%d, expected release of at least %d", before, allocated, after, tc.size)
			}
		})
	}
}
