//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

// TestGridSampleTorchParity checks the Metal grid_sample kernel against
// PyTorch (scripts/golden_grid_sample.py) in float32, including points
// outside the image and a single-row input.
func TestGridSampleTorchParity(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	mb, ok := backend.Get(backend.Metal)
	if !ok {
		t.Fatal("metal backend not registered")
	}
	if _, ok := mb.Kernel(backend.OpGridSample, tensor.F32); !ok {
		t.Fatal("metal has no f32 grid_sample kernel")
	}
	opfixture.CheckGridSample(t, mb, tensor.F32, 2e-6)
	opfixture.CheckGridSamplePadding(t, mb, tensor.F32)
}
