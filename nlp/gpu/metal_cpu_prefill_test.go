//go:build darwin && cgo

package gpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// A prompt whose long batches share the feed-forward layers with the CPU
// ends in the logits of an all-Metal decoder.
func TestMetalCPUPrefillMatchesMetal(t *testing.T) {
	if (metal.Backend{}).NewCPUPrefill() == nil {
		t.Skip("CPU prefill requires an M2 Pro")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 1024, Dim: 2048, Heads: 16, KVHeads: 4,
		Layers: 2, Hidden: 2560, Eps: 1e-5, RopeBase: 10000}, nil)
	prompt := make([]int32, 700)
	for i := range prompt {
		prompt[i] = int32(5 + i*7%113)
	}
	run := func(options ...MetalBatchOption) []float32 {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 1024, options...)
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		seq := []gpudecode.BatchSequence{dec.NewSequence()}
		prefillChunks(t, dec.(*batchedMetalDecoder), seq, [][]int32{prompt}, 512)
		return batchLogits(t, dec.(*batchedMetalDecoder), seq, []int32{9})
	}
	want, got := run(), run(WithMetalCPUPrefill())
	var worst, scale float64
	same := true
	for i, v := range want {
		worst = max(worst, math.Abs(float64(got[i]-v)))
		scale = max(scale, math.Abs(float64(v)))
		same = same && got[i] == v
	}
	if worst > 5e-3*scale {
		t.Fatalf("logits differ by %g (largest logit %g)", worst, scale)
	}
	if same {
		t.Fatal("identical logits: the CPU computed nothing")
	}
}

func TestMetalCPUPrefillRejectsMoE(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	if dec, err := NewBatchedMetalFromGGUF(raw, 1, 64, WithMetalCPUPrefill()); err == nil {
		dec.Close()
		t.Fatal("MoE checkpoint accepted CPU prefill")
	}
}
