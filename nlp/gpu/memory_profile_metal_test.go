//go:build darwin && cgo

package gpu

import (
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func TestMappedMetalMemoryProfile(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	t.Run("dense-fixture", func(t *testing.T) {
		raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 256, Ctx: 4096, Dim: 512, Heads: 4, KVHeads: 2,
			Layers: 4, Hidden: 768, Eps: 1e-5, RopeBase: 10000}, nil)
		checkMappedAllocation(t, raw, 4096, 1)
	})
	t.Run("hybrid-fixture", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		// The driver can round each small buffer to a separate page.
		// Use enough recurrent slots that the 5% check measures state
		// sizing even on devices with page-granular accounting.
		checkMappedAllocation(t, raw, 24, 64)
	})
	t.Run("host-experts", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		for _, layers := range [][]int{{1, 3}, {0, 1, 2, 3}} {
			checkMappedAllocation(t, raw, 24, 64, WithMetalCPUExperts(layers))
		}
	})
	t.Run("streamed-experts", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		checkMappedAllocation(t, raw, 24, 64, WithMetalExpertStream(9))
	})
	root := os.Getenv("GOAI_MODEL_MEMORY_ROOT")
	if root == "" {
		return
	}
	for _, pattern := range []string{
		"qwen35/Qwen3.5-2B-Q4_K_M.gguf",
		"gemma3-vision/gemma-3-4b-it-Q4_K_M.gguf",
		"qwen4/run-*/*/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
		"qwen4/run-*/*/tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
		"qwen4/run-*/*/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
		"qwen4/run-*/*/smollm2-1.7b-instruct-q4_k_m.gguf",
		"qwen4/run-*/*/tiny-Q5_1.gguf",
		"qwen4/run-*/*/tiny-Q5_0.gguf",
		"qwen4/run-*/*/tiny-Q5_K_M.gguf",
		"qwen4/run-*/*/tiny-Q4_0.gguf",
		"qwen35/Qwen3.5-9B-Q4_K_M.gguf",
		"qwen35/Qwen3.8-27B-Q4_K_M.gguf",
		"qwen35/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
		"dense-metal/Phi-4-mini-instruct-Q4_K_M.gguf",
		"dense-metal/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
		"dense-metal/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
		"dense-metal/Qwen3-8B-Q4_K_M.gguf",
		"dense-metal/granite-4.2-3b-Q4_K_M.gguf",
		"k2-horizon/Diplodocus-preview-Q4_K_M.gguf",
		"translation/Hy-MT2-1.8B-Q4_K_M.gguf",
		"translation/Hy-MT3-1.8B-Q4_K_M.gguf",
		"translation/Hy-MT3-7B-Q4_K_M.gguf",
		"hfcache-gemma/hf/*/*/*/gemma-3-4b-it-qat-Q4_0.gguf",
		"qwen4/run-*/*/Qwen3-30B-A3B-layer*-Q4_K_M.gguf",
		"qwen4/run-*/*/tiny-mixtral-*.gguf",
		"gemma3/gemma-3-1b-it-Q4_K_M.gguf",
		"nemotron/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
		"gpt-oss/gpt-oss-20b-MXFP4.gguf",
		"spark/Sharp-Spark-X2.5-4B-Q4_K_XL.gguf",
		"liquid/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
		"liquid/LFM2.5-24B-A2B-Q4_K_M.gguf",
		"liquid/LFM3-1.7B-Q4_K_M.gguf",
		"inkling2/Inkling-2-Mini-UD-Q4_K_M.gguf",
		"qwen4/run-*/*/Qwen1.5-MoE-A2.7B-Chat.Q4_K_M.gguf",
		"qwen4/run-*/*/Qwen3-30B-A3B-Q4_K_M.gguf",
		"qwen4/run-*/*/DeepSeek-V2-Lite-Chat-Q4_K_M.gguf",
	} {
		// Benchmark runs keep their own generated directory names.
		matches, err := fs.Glob(os.DirFS(root), pattern)
		if err != nil {
			t.Fatal(err)
		}
		if len(matches) == 0 {
			t.Run(filepath.Base(pattern), func(t *testing.T) { t.Skip("checkpoint not available") })
		}
		for _, name := range matches {
			t.Run(filepath.Base(name), func(t *testing.T) {
				raw, err := gguf.OpenRawModel(filepath.Join(root, name))
				if err != nil {
					t.Fatal(err)
				}
				defer raw.Close()
				if arch := raw.Metadata["general.architecture"]; arch == "k2-horizon" || arch == "spark2_5" || arch == "inkling2_loop" {
					checkMappedAllocation(t, raw, 0, 1)
				} else {
					checkMappedAllocation(t, raw, 1024, 1)
				}
			})
		}
	}
}

func checkMappedAllocation(t *testing.T, raw *gguf.RawFileHandle, context, slots int, options ...MetalBatchOption) {
	t.Helper()
	memory, err := ProfileGGUF(raw, options...)
	if err != nil {
		t.Fatal(err)
	}
	_, before, _, ok := metal.MemoryBudget()
	if !ok {
		t.Fatal("Metal memory accounting unavailable")
	}
	var loadedContext int
	switch memory.architecture {
	case "deepseek2", "gpt-oss", "hunyuan-dense", "inkling2_loop", "lfm2", "lfm2moe", "lfm3", "mixtral", "nemotron", "nemotron_h", "nemotron_h_moe", "qwen2moe", "qwen3moe", "spark2_5":
		model, err := NewMetalFromGGUF(raw, context)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Release()
		loadedContext = model.Ctx()
	default:
		model, err := NewBatchedMetalFromGGUF(raw, slots, context, options...)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Close()
		loadedContext = model.Ctx()
	}
	wantContext := context
	if wantContext == 0 {
		wantContext = min(8192, memory.TrainedContext)
	}
	if loadedContext != wantContext {
		t.Fatalf("decoder chose %d context tokens, want %d", loadedContext, wantContext)
	}
	req := MetalMemoryRequest{Slots: slots, Context: loadedContext}
	req.Budget, err = memory.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := memory.PlanMetalMemory(req); err != nil {
		t.Fatalf("minimum working set: %v", err)
	}
	req.Budget--
	if _, err := memory.PlanMetalMemory(req); err == nil {
		t.Fatal("accepted one byte below the minimum working set")
	}
	_, after, _, ok := metal.MemoryBudget()
	actual, estimate := after-before, memory.ProjectedMetalBytes(wantContext, slots)
	if !ok || actual <= 0 {
		t.Fatalf("invalid Metal allocation delta: before=%d after=%d", before, after)
	}
	delta := math.Abs(float64(actual-estimate) / float64(actual))
	t.Logf("actual=%d estimate=%d delta=%.2f%% weights=%d metalWeights=%d kvPerToken=%d statePerStream=%d fixed=%d",
		actual, estimate, 100*delta, memory.Weights, memory.MetalWeights, memory.KVBytes(false), memory.StatePerStream, memory.FixedScratch)
	if delta > 0.05 {
		t.Errorf("initial Metal allocation projection differs by %.2f%%, want at most 5%%", 100*delta)
	}
}
