//go:build darwin && cgo

package gpu

import (
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

func TestMappedK2HorizonMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 128, Dim: 256, Heads: 2, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-6, RopeBase: 1e7}
	base, err := nlp.NewLlama(cfg, 13)
	if err != nil {
		t.Fatal(err)
	}
	meta, weights := nlp.Qwen3ToGGUF(base)
	for key, value := range meta {
		if suffix, ok := strings.CutPrefix(key, "qwen3."); ok {
			meta["k2-horizon."+suffix] = value
			delete(meta, key)
		}
	}
	meta["general.architecture"] = "k2-horizon"
	meta["k2-horizon.attention.group_norm_groups"] = uint32(4)
	raw := mappedQuantFixture(t, meta, weights, nil)
	ref, err := nlp.QuantDenseFromMappedGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	if ref.RMSNormGroups != 4 {
		t.Fatal("group count did not survive checkpoint load")
	}
	cpu := backend.NewContext()
	prompt := []int{1, 17, 13, 39, 67, 81, 27, 84}
	after := append(append([]int(nil), prompt...), 21)
	wantBefore, err := ref.Forward(cpu, prompt)
	if err != nil {
		t.Fatal(err)
	}
	wantAfter, err := ref.Forward(cpu, after)
	if err != nil {
		t.Fatal(err)
	}
	check := func(got, want []float32) {
		t.Helper()
		for i, v := range want {
			if delta := math.Abs(float64(got[i] - v)); !(delta < 0.008*max(1, math.Abs(float64(v)))) {
				t.Fatalf("logit %d Metal=%g CPU=%g", i, got[i], v)
			}
		}
	}
	d, err := NewMetalFromGGUF(raw, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	before, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	check(before, wantBefore.Storage().F32()[(len(prompt)-1)*cfg.Vocab:])
	afterMetal, err := d.Step(21, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	want := wantAfter.Storage().F32()[(len(after)-1)*cfg.Vocab:]
	check(afterMetal, want)
	batch, err := NewBatchedMetalFromGGUF(raw, 4, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	seqs := make([]gpudecode.BatchSequence, 4)
	prompts := make([][]int32, len(seqs))
	next := make([]int32, len(seqs))
	for i := range seqs {
		seqs[i] = batch.NewSequence()
		if seqs[i] == nil {
			t.Fatalf("no batch slot %d", i)
		}
		defer seqs[i].Release()
		for _, tok := range prompt {
			prompts[i] = append(prompts[i], int32(tok))
		}
		next[i] = 21
	}
	if _, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(seqs, prompts); err != nil {
		t.Fatal(err)
	}
	logits, err := batch.Logits(seqs, next)
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	got := make([]float32, len(seqs)*cfg.Vocab)
	if err := logits.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i := range seqs {
		check(got[i*cfg.Vocab:][:cfg.Vocab], want)
	}
}
