//go:build darwin && cgo

package metal

import (
	"errors"
	"testing"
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
