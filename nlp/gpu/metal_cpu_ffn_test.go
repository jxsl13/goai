//go:build darwin && cgo

package gpu

import (
	"math"
	"testing"

	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

// Blocks whose feed-forward runs on the CPU give the logits of an
// all-Metal decoder, for prefill and decode, with and without a page pool.
func TestMetalCPUFFNMatchesMetal(t *testing.T) {
	const ctxSize = 1024
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 3, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	pools := map[string][]MetalBatchOption{"contiguous": nil}
	if (metal.Backend{}).PagedF16KVAvailable() {
		pools["paged"] = []MetalBatchOption{WithMetalKVPoolBytes(8 << 20)}
	}
	for name, pool := range pools {
		t.Run(name, func(t *testing.T) {
			open := func(options ...MetalBatchOption) *batchedMetalDecoder {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, append(options, pool...)...)
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(dec.Close)
				return dec.(*batchedMetalDecoder)
			}
			device, host := open(), open(WithMetalCPUFFN([]int{0, 2}))
			for i, b := range host.model.blocks {
				hosted := i != 1
				if (b.hostFFN != nil) != hosted || hosted && (b.wG != nil || b.wGU != nil || b.wU != nil || b.wD != nil) {
					t.Fatalf("block %d: host FFN %v, device weights %v %v %v %v", i, b.hostFFN != nil, b.wG, b.wGU, b.wU, b.wD)
				}
			}
			if host.model.ops.asyncEncode {
				t.Fatal("host FFN decoder still pre-encodes the next step")
			}
			// The concurrent decode recorder cannot wait for the CPU either.
			if device.model.ops.newDecodeRecorder == nil {
				t.Fatal("fixture no longer uses the concurrent decode recorder")
			}
			if host.model.ops.newDecodeRecorder != nil {
				t.Fatal("host FFN decoder still uses the concurrent decode recorder")
			}
			prompts := [][]int32{make([]int32, 300), make([]int32, 33), make([]int32, 1)}
			for i, prompt := range prompts {
				for j := range prompt {
					prompt[j] = int32(5 + (j*7+i*3)%41)
				}
			}
			a, b := make([]gpudecode.BatchSequence, 3), make([]gpudecode.BatchSequence, 3)
			for i := range a {
				a[i], b[i] = device.NewSequence(), host.NewSequence()
			}
			prefillChunks(t, device, a, prompts, 300)
			prefillChunks(t, host, b, prompts, 300)
			for step, ids := range [][]int32{{9, 10, 11}, {12, 13, 14}} {
				want, got := batchLogits(t, device, a, ids), batchLogits(t, host, b, ids)
				var worst, scale float64
				for i, v := range want {
					worst = max(worst, math.Abs(float64(got[i]-v)))
					scale = max(scale, math.Abs(float64(v)))
				}
				if worst > 2e-3*scale {
					t.Fatalf("step %d: CPU FFN logits differ by %g (largest logit %g)", step, worst, scale)
				}
			}
		})
	}
}

// A CPU FFN request the decoder cannot honour fails instead of silently
// keeping the weights on Metal.
func TestMetalCPUFFNRejectsUnsupportedBlocks(t *testing.T) {
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	for name, layers := range map[string][]int{"negative": {-1}, "past depth": {2}} {
		if dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 256, WithMetalCPUFFN(layers)); err == nil {
			dec.Close()
			t.Fatalf("%s: CPU FFN block accepted", name)
		}
	}
	qwen := batchPrefixFixture(t, "qwen35", 256)
	if dec, err := NewBatchedQuantMetalFromGGUF(qwen, 1, 256, WithMetalCPUFFN([]int{0})); err == nil {
		dec.Close()
		t.Fatal("Qwen3.5 accepted a dense CPU FFN placement")
	}
}

// The memory profile counts CPU FFN bytes on the host, not in Metal weights.
func TestProfileGGUFPlacesCPUFFN(t *testing.T) {
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	all, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	placed, err := ProfileGGUF(raw, WithMetalCPUFFN([]int{1}))
	if err != nil {
		t.Fatal(err)
	}
	var ffn int64
	for _, suffix := range []string{"gate", "up", "down"} {
		ffn += int64(len(raw.Tensors["blk.1.ffn_"+suffix+".weight"].Data))
	}
	if placed.HostExpertBytes != ffn || placed.MetalWeights >= all.MetalWeights || all.MetalWeights-placed.MetalWeights < ffn {
		t.Fatalf("CPU FFN profile: host %d (want %d), Metal %d -> %d", placed.HostExpertBytes, ffn, all.MetalWeights, placed.MetalWeights)
	}
	if _, err := ProfileGGUF(raw, WithMetalCPUFFN([]int{2})); err == nil {
		t.Fatal("profile accepted a CPU FFN block past the model depth")
	}
}

// smallMetal is the Metal device with a chosen working-set budget.
type smallMetal struct {
	metal.Backend
	budget int64
}

func (s smallMetal) AvailableMemory() (int64, bool) { return s.budget, true }

// A model whose weights exceed the Metal working set opens once enough
// feed-forward weights stay on the CPU.
func TestMetalCPUFFNExtendsBudget(t *testing.T) {
	const ctxSize = 256
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 2048, Eps: 1e-5, RopeBase: 10000}, nil)
	profile, err := ProfileGGUF(raw, WithMetalCPUFFN([]int{0, 1}))
	if err != nil {
		t.Fatal(err)
	}
	fixed, err := profile.fixedMetalBytes(1)
	if err != nil {
		t.Fatal(err)
	}
	needed := fixed + ctxSize*profile.KVPerToken[kvF16] - profile.HostExpertBytes
	open := func(budget int64, options ...MetalBatchOption) error {
		var cfg metalBatchConfig
		for _, option := range options {
			option(&cfg)
		}
		dec, err := newQuantOnMetal(smallMetal{budget: budget}, raw, ctxSize, 1, cfg)
		if err == nil {
			dec.Release()
		}
		return err
	}
	if err := open(needed); err == nil {
		t.Fatal("the model fits without CPU weights; the budget tests nothing")
	}
	if err := open(needed, WithMetalCPUFFN([]int{0, 1})); err != nil {
		t.Fatal(err)
	}
	if err := open(needed-1, WithMetalCPUFFN([]int{0, 1})); err == nil {
		t.Fatal("the decoder ignores the working-set budget")
	}
}
