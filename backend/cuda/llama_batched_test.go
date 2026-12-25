//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type otherBatchSequence []int

func (s otherBatchSequence) Len() int { return len(s) }
func (otherBatchSequence) Release()   {}

func TestBatchedDecoderF16RejectsInvalidSequencesBeforeReservation(t *testing.T) {
	newDecoder := func() *batchedLlamaF16 {
		return &batchedLlamaF16{
			maxSeqs: 2, maxLen: 32, vocab: 64,
			layers: make([]*b4Layer, 2),
			pools: []*PagedKVPool{
				{blockSize: 16, free: []int32{0, 1}},
				{blockSize: 16, free: []int32{0, 1}},
			},
		}
	}
	d, other := newDecoder(), newDecoder()
	s := d.NewSequence()
	alias := *s.(*batchedLlamaSeq)
	mixed := &batchedLlamaSeq{kv: []*SeqKV{d.pools[0].NewSeqKV(), other.pools[1].NewSeqKV()}}
	for _, tc := range []struct {
		name string
		bad  gpudecode.BatchSequence
	}{
		{"nil", nil},
		{"typed nil", (*batchedLlamaSeq)(nil)},
		{"foreign type", otherBatchSequence{1}},
		{"other decoder", other.NewSequence()},
		{"duplicate", s},
		{"aliased KV", &alias},
		{"missing layers", &batchedLlamaSeq{}},
		{"short layer list", &batchedLlamaSeq{kv: alias.kv[:1]}},
		{"long layer list", &batchedLlamaSeq{kv: []*SeqKV{alias.kv[0], alias.kv[1], alias.kv[1]}}},
		{"nil second layer", &batchedLlamaSeq{kv: []*SeqKV{d.pools[0].NewSeqKV(), nil}}},
		{"foreign second pool", mixed},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// A valid first row must also remain untouched when a later row is invalid.
			active := []gpudecode.BatchSequence{s, tc.bad}
			tokens := []int32{1, 2}
			if out, err := d.Logits(active, tokens); err == nil || out != nil {
				t.Fatalf("Logits returned %v, %v; want nil and an error", out, err)
			}
			if out, err := d.Decode(active, tokens); err == nil || out != nil {
				t.Fatalf("Decode returned %v, %v; want nil and an error", out, err)
			}
			if s.Len() != 0 {
				t.Fatalf("rejected batch advanced the first row to %d", s.Len())
			}
			for i := range d.pools {
				if d.pools[i].FreeBlocks() != 2 || other.pools[i].FreeBlocks() != 2 {
					t.Fatalf("rejected batch reserved a page in layer %d", i)
				}
			}
		})
	}
}

func TestBatchedDecoderF16RetryAfterAppend(t *testing.T) {
	if !Available() {
		t.Skip("no CUDA device")
	}
	cfg := nlp.LlamaConfig{Vocab: 32, Ctx: 16, Dim: 64, Heads: 1, KVHeads: 1, Layers: 2,
		Hidden: 128, Eps: 1e-5, RopeBase: 10000}
	m, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	d, err := newBatchedLlamaF16(testLlamaWeights(m), 1, cfg.Ctx)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	s := d.NewSequence()
	handles := s.(*batchedLlamaSeq).kv
	defer s.Release()
	// Fail the output projection after every layer has reserved and written its KV slot.
	head := d.outW
	d.outW = &ResidentBF16{}
	out, err := d.Logits([]gpudecode.BatchSequence{s}, []int32{3})
	d.outW = head
	if err == nil {
		out.Free()
		t.Fatal("invalid output projection accepted")
	}
	for i, kv := range handles {
		if n := kv.Len(); n != 0 {
			t.Fatalf("failed step advanced layer %d to %d", i, n)
		}
		if p := d.pools[i]; p.FreeBlocks() != p.NumBlocks()-1 {
			t.Fatalf("failed step reserved %d blocks for layer %d, want 1", p.NumBlocks()-p.FreeBlocks(), i)
		}
	}
	out, err = d.Logits([]gpudecode.BatchSequence{s}, []int32{17})
	if err != nil {
		t.Fatal(err)
	}
	defer out.Free()
	for i, kv := range handles {
		if n := kv.Len(); n != 1 {
			t.Fatalf("retry advanced layer %d to %d, want 1", i, n)
		}
		if p := d.pools[i]; p.FreeBlocks() != p.NumBlocks()-1 {
			t.Fatalf("retry reserved another block for layer %d", i)
		}
	}
	fresh := d.NewSequence()
	defer fresh.Release()
	ref, err := d.Logits([]gpudecode.BatchSequence{fresh}, []int32{17})
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Free()
	got, want := make([]float32, cfg.Vocab), make([]float32, cfg.Vocab)
	if err := out.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	if err := ref.DownloadF32(want); err != nil {
		t.Fatal(err)
	}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("retry logit %d = %g, fresh sequence = %g", i, got[i], want[i])
		}
	}
}
