//go:build vulkan && cgo

package vulkan_test

import (
	"testing"

	"github.com/jxsl13/goai/backend/vulkan"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

func TestConvTranspose2DParity(t *testing.T) {
	if !vulkan.Available() {
		t.Skip("requires Vulkan")
	}
	opfixture.CheckConvTranspose2D(t, vulkan.Backend{}, tensor.F32, 2e-5)
}
