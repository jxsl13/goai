//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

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
	handles := gpudecode.SequenceState(s).(*batchedLlamaSeq).kv
	defer s.Release()
	for _, invalid := range [][]*SeqKV{handles[:1], {handles[0], handles[1], handles[0]}} {
		if out, err := d.Logits([]*gpudecode.BatchedSeq{gpudecode.NewBatchedSeq(&batchedLlamaSeq{kv: invalid})}, []int32{3}); err == nil {
			out.Free()
			t.Fatalf("accepted %d KV layers, want %d", len(invalid), cfg.Layers)
		}
	}
	// Fail the output projection after every layer has reserved and written its KV slot.
	head := d.outW
	d.outW = &ResidentBF16{}
	out, err := d.Logits([]*gpudecode.BatchedSeq{s}, []int32{3})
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
	out, err = d.Logits([]*gpudecode.BatchedSeq{s}, []int32{17})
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
	ref, err := d.Logits([]*gpudecode.BatchedSeq{fresh}, []int32{17})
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
