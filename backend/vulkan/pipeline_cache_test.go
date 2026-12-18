//go:build vulkan && cgo

package vulkan

import (
	"os"
	"os/exec"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// The bridge keeps shader addresses as cache keys until process exit.
var pipelineTestPins runtime.Pinner

func TestVulkanPipelineCacheGrowth(t *testing.T) {
	if !Available() {
		t.Skip("no Vulkan compute device")
	}
	const child = "GOAI_TEST_VK_PIPELINE_GROWTH"
	if os.Getenv(child) != "1" {
		// Isolate the temporary shader keys and Vulkan pipeline objects.
		cmd := exec.Command(os.Args[0], "-test.run=^TestVulkanPipelineCacheGrowth$")
		cmd.Env = append(os.Environ(), child+"=1")
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("pipeline cache growth: %v\n%s", err, out)
		}
		return
	}

	ctx := backend.NewContext().WithBackend(Backend{})
	run := func(module []byte, i int) {
		t.Helper()
		// At position zero RoPE must return the supplied values exactly.
		values := []float32{float32(i + 1), -0.5}
		x := tensor.WrapFloat32(tensor.Shape{1, 2}, values)
		out, err := ropeKernelF32(backend.OpRoPE, module)(ctx, []*tensor.Tensor{x}, backend.RoPEAttrs{})
		if err != nil {
			t.Fatalf("shader key %d: %v", i, err)
		}
		if !slices.Equal(out[0].Storage().F32(), values) {
			t.Fatalf("shader key %d: got %v, want %v", i, out[0].Storage().F32(), values)
		}
	}
	run(ropeSpirv, 0)
	// Use a supported shader at distinct stable addresses to exercise 65
	// cache keys even on ICDs that support few optional compute kernels.
	for i := 1; i < 65; i++ {
		module := slices.Clone(ropeSpirv)
		pipelineTestPins.Pin(&module[0])
		run(module, i)
	}
	run(ropeSpirv, 65)
}
