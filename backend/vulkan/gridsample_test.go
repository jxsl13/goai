//go:build vulkan && cgo

package vulkan_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/vulkan"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

// TestGridSampleTorchParity checks the Vulkan grid_sample shader against
// PyTorch (scripts/golden_grid_sample.py) in float32, including points
// outside the image and a single-row input.
func TestGridSampleTorchParity(t *testing.T) {
	if !vulkan.Available() {
		t.Skip("Vulkan unavailable")
	}
	vb, ok := backend.Get(backend.Vulkan)
	if !ok {
		t.Fatal("vulkan backend not registered")
	}
	if _, ok := vb.Kernel(backend.OpGridSample, tensor.F32); !ok {
		t.Fatal("vulkan has no f32 grid_sample kernel")
	}
	opfixture.CheckGridSample(t, vb, tensor.F32, 2e-6)
	opfixture.CheckGridSamplePadding(t, vb, tensor.F32)
}
