//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"os"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestCUDAF16KVDecodeSpeed A/Bs long-context decode throughput: at ~1024 cached tokens the flash kernel
// is K/V-read-bound, so f16 storage (half the bytes) should decode faster than f32. Logs the ratio.
func TestCUDAF16KVDecodeSpeed(t *testing.T) {
	if testing.Short() {
		t.Skip("model-loading integration test")
	}
	if !Available() {
		t.Skip("cuda: no CUDA-capable device")
	}
	if _, err := os.Stat(glModelPath); err != nil {
		t.Skipf("model not present (%s)", glModelPath)
	}
	f, err := gguf.ReadFile(glModelPath)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.LlamaFromGGUF(f.Metadata, f.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	const prefill, steps = 1024, 96
	measure := func(useF16 bool) float64 {
		var gd *llamaGraph
		if useF16 {
			gd, err = newLlamaQ4KGraph(testLlamaWeights(model), prefill+steps+8, true)
		} else {
			gd, err = newLlamaQ4KGraph(testLlamaWeights(model), prefill+steps+8, false)
		}
		if err != nil {
			t.Fatal(err)
		}
		defer gd.Release()
		prompt := make([]int, prefill)
		for i := range prompt {
			prompt[i] = (i*131 + 1) % model.Config.Vocab
		}
		if _, err = gd.Prefill(prompt); err != nil {
			t.Fatal(err)
		}
		if err = gd.Capture(); err != nil {
			t.Fatal(err)
		}
		tk := 1
		must0(t, gd.pos.Set(prefill))
		must0(t, gd.emb.EmbedInto([]int32{int32(tk)}, gd.dx))
		must0(t, gd.graph.Launch())
		must0(t, GraphSync())
		t0 := time.Now()
		for d := 0; d < steps; d++ {
			tk = gd.logits.Argmax()
			must0(t, gd.pos.Set(prefill+1+d))
			must0(t, gd.emb.EmbedInto([]int32{int32(tk)}, gd.dx))
			must0(t, gd.graph.Launch())
			must0(t, GraphSync())
		}
		return float64(steps) / time.Since(t0).Seconds()
	}
	f32 := measure(false)
	f16 := measure(true)
	t.Logf("long-ctx(%d) decode: f32-KV %.1f tok/s, f16-KV %.1f tok/s = %.2fx", prefill, f32, f16, f16/f32)
}
