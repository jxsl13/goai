//go:build vulkan && cgo

package gpu

import (
	"testing"

	"github.com/jxsl13/goai/backend/vulkan"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQuantQwen35Vulkan(t *testing.T) {
	if !(vulkan.Backend{}).SupportsGatedDelta128() {
		t.Skip("requires Vulkan compute subgroups with 32-lane shuffle")
	}
	testQuantQwen35Decoder(t, testutil.WriteQwen35GGUF, NewVulkanFromGGUF)
}
