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
