//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// This edited Phi-4 Mini prompt has two near-tied ways to start the
// same text. Match the per-slot context before comparing LongRoPE scores.
func TestPhi4MiniPrefillContext(t *testing.T) {
	path := os.Getenv("GOAI_TEST_PHI4_MINI_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_PHI4_MINI_Q4_K")
	}
	const limit = 256
	ids := []int32{
		3600, 11, 9403, 854, 11, 5640, 5821, 11, 321, 279, 1324, 314,
		6522, 20406, 13, 2302, 9150, 1330, 10964, 321, 1830, 836, 22980, 1754,
		1936, 13, 24323, 287, 2426, 264, 2880, 314, 279, 8059, 1433, 748,
		5395, 628, 1716, 9403, 12348, 321, 3019, 836, 14856, 13, 357, 14689,
		6522, 3790, 28051, 6265, 11, 30801, 11, 321, 12266, 30459, 13, 39132,
		82, 3150, 33606, 11, 9403, 854, 11, 5640, 5821, 11, 321, 279,
		1324, 314, 6522, 20406, 13, 2302, 9150, 1330, 10964, 321, 1830, 836,
		22980, 1754, 1936, 13, 24323, 287, 2426, 264, 2880, 314, 279, 8059,
		1433, 748, 5395, 628, 1716, 9403, 12348, 321, 3019, 836, 10063, 13,
		357, 14689, 6522, 3790, 28051, 6265, 21063, 30801, 11, 321, 13,
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := nlp.QuantPhi3FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	m.Config.Ctx = limit
	dev, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	ctx := backend.NewContext().WithBackend(dev)
	cache := m.NewCache()
	var ref []float32
	for i, id := range ids {
		logits, err := m.DecodeStep(ctx, cache, int(id), i)
		if err != nil {
			t.Fatal(err)
		}
		if i+1 == len(ids) {
			ref = make([]float32, logits.Shape()[1])
			for j := range ref {
				ref[j] = float32(logits.AtF64(0, j))
			}
		}
	}
	b := openDenseReplayBatch(t, path, 1, limit)
	for _, split := range []int{0, 96, 106, 114} {
		seq := b.NewSequence()
		for _, chunk := range [][]int32{ids[:split], ids[split : len(ids)-1]} {
			if len(chunk) > 0 {
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{chunk}); err != nil {
					t.Fatal(err)
				}
			}
		}
		got := readPagedLogits(t, b, seq, ids[len(ids)-1])
		seq.Release()
		const space, word = 220, 55110
		top := slices.Index(got, slices.Max(got))
		gap := got[word] - got[space]
		t.Logf("split %d top %d gap %.6f CPU gap %.6f", split, top, gap, ref[word]-ref[space])
		if top != space && top != word {
			t.Errorf("unexpected first token %d", top)
		}
		for _, id := range []int{space, word} {
			if !(math.Abs(float64(got[id]-ref[id])) < 0.03) {
				t.Errorf("split %d token %d got %g, CPU %g", split, id, got[id], ref[id])
			}
		}
	}
}
