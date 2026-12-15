//go:build vulkan && cgo

package vulkan_test

import (
	"testing"

	"github.com/jxsl13/goai/backend/vulkan"
	"github.com/jxsl13/goai/internal/opfixture"
)

func TestMaxPool2DParity(t *testing.T) {
	if !vulkan.Available() {
		t.Skip("requires Vulkan")
	}
	opfixture.CheckMaxPool2D(t, vulkan.Backend{})
}
