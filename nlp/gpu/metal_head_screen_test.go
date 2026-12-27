//go:build darwin && cgo

package gpu

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// randomQ6 replaces a tensor by random Q6_K rows. Weights of one magnitude
// leave little error in their high bits, so that even a small vocabulary has
// tokens to drop.
func randomQ6(t *testing.T, raw *gguf.RawFileHandle, name string, rows, width int, seed uint64, signs bool) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 1))
	matrix := tensor.New(tensor.F32, tensor.Shape{rows, width})
	for i := range matrix.Storage().F32() {
		v := rng.NormFloat64()
		if signs {
			v = math.Copysign(1, v)
		}
		matrix.Storage().F32()[i] = float32(v) * 0.1
	}
	data, err := gguf.Quantize(matrix, gguf.Q6_K)
	if err != nil {
		t.Fatal(err)
	}
	raw.Tensors[name] = gguf.QuantTensor{Shape: tensor.Shape{rows, width}, GGType: uint32(gguf.Q6_K), Data: data}
}

// screenedLogits returns the number of tokens that the last pass dropped.
func screenedLogits(t *testing.T, d *Decoder) int {
	t.Helper()
	row := make([]float32, d.v)
	if err := d.logits.b.DownloadF32(row); err != nil {
		t.Fatal(err)
	}
	dropped := 0
	for _, v := range row {
		if math.IsInf(float64(v), -1) {
			dropped++
		}
	}
	return dropped
}

func TestMetalHeadScreenKeepsTokens(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 512, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, func(string) gguf.QuantType { return gguf.Q4_K })
	delete(raw.Tensors, "output.weight")
	randomQ6(t, raw, "token_embd.weight", 512, 256, 3, false)
	memory, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(512 * (64 + 16 + 2)); memory.HeadScreen != want {
		t.Fatalf("the profile asks for %d bytes, want %d", memory.HeadScreen, want)
	}
	open := func(options ...MetalBatchOption) *batchedMetalDecoder {
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 4, 0, append(options, WithMetalKVPoolTokens(1024))...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(dec.Close)
		return dec.(*batchedMetalDecoder)
	}
	full, screened := open(), open(WithMetalHeadScreen())
	if full.model.headScreen != nil || screened.model.headScreen == nil {
		t.Fatal("the option does not select the screen")
	}
	run := func(b *batchedMetalDecoder, streams int) (out [][]int32) {
		seqs, tokens := make([]gpudecode.BatchSequence, streams), make([]int32, streams)
		for i := range seqs {
			seqs[i], tokens[i] = b.NewSequence(), int32(7+31*i)
			defer seqs[i].Release()
		}
		for range 40 {
			next, err := b.Decode(seqs, tokens)
			if err != nil {
				t.Fatal(err)
			}
			tokens = next
			out = append(out, slices.Clone(next))
		}
		return out
	}
	for streams := 1; streams <= 4; streams++ {
		if want, got := run(full, streams), run(screened, streams); !slices.EqualFunc(got, want, slices.Equal[[]int32]) {
			t.Fatalf("%d streams: tokens %v, want %v", streams, got, want)
		}
		if dropped := screenedLogits(t, screened.model); streams == 1 && dropped == 0 {
			t.Fatal("a lone stream computed every logit")
		}
	}
	// A caller that asks for logits gets all of them.
	seq := screened.NewSequence()
	defer seq.Release()
	logits, err := screened.Logits([]gpudecode.BatchSequence{seq}, []int32{7})
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	row := make([]float32, 512)
	if err := logits.DownloadF32(row); err != nil {
		t.Fatal(err)
	}
	if slices.ContainsFunc(row, func(v float32) bool { return math.IsInf(float64(v), 0) }) {
		t.Fatal("requested logits are incomplete")
	}

	// Steps that run ahead of the host choose from the same logits.
	reply := func(options ...MetalBatchOption) []int {
		s := openAhead(t, raw, 2, true, SpeculativeOff, append(options, WithMetalKVPoolTokens(1024))...)
		tokens := readTokens(t, s.submit(t, context.Background(), []int{9, 3, 22}, 40), 40)
		if s.probe.submitted == 0 {
			t.Fatal("no step ran ahead")
		}
		if dropped := screenedLogits(t, s.probe.model); (dropped > 0) != (len(options) > 0) {
			t.Fatalf("dropped %d tokens with options %d", dropped, len(options))
		}
		return tokens
	}
	if want, got := reply(), reply(WithMetalHeadScreen()); !slices.Equal(got, want) {
		t.Fatalf("ahead: tokens %v, want %v", got, want)
	}
}

// The MTP head uses the screen of the model only if it projects with the same
// tensor.
func TestMetalHeadScreenDraftsAlike(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const dim = 256
	for _, separate := range []bool{false, true} {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		c := testutil.Qwen35Fixture
		if err := testutil.AppendQwen35Draft(raw.RawFile, c.Layers, dim); err != nil {
			t.Fatal(err)
		}
		randomQ6(t, raw, "output.weight", c.Vocab, dim, 5, true)
		// The fixture's zero merge weight would make every draft equal.
		randomQ6(t, raw, "blk.4.nextn.eh_proj.weight", dim, 2*dim, 7, true)
		if separate {
			randomQ6(t, raw, "blk.4.nextn.shared_head_head.weight", c.Vocab, dim, 6, true)
		}
		run := func(options ...MetalBatchOption) (picks []int32, tokens [][]int) {
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 64, options...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			if err := b.enableMTP(); err != nil {
				t.Fatal(err)
			}
			if shared := b.mtp.draft.headScreen != nil; shared != (len(options) > 0 && !separate) {
				t.Fatalf("separate head %v: draft screen %v", separate, shared)
			}
			seq := b.newSequenceForMTP(nil)
			seqs := []gpudecode.BatchSequence{seq}
			next, err := b.Prefill(seqs, [][]int32{{5, 6, 8, 4, 17}})
			if err != nil {
				t.Fatal(err)
			}
			for range 8 {
				if err := b.prepare(seqs, next); err != nil {
					t.Fatal(err)
				}
				windows, _, err := b.draftMTP(next, []int{1})
				if err != nil {
					t.Fatal(err)
				}
				tokens = append(tokens, slices.Clone(windows[0]))
				verified, err := b.verifyDrafts(seqs, windows)
				if err != nil {
					t.Fatal(err)
				}
				for _, id := range verified[0] {
					picks = append(picks, int32(id))
				}
				next[0] = picks[len(picks)-1]
			}
			if dropped := screenedLogits(t, b.mtp.draft); (dropped > 0) != (len(options) > 0 && !separate) {
				t.Fatalf("separate head %v: the draft dropped %d tokens", separate, dropped)
			}
			return picks, tokens
		}
		wantPicks, wantDrafts := run()
		picks, drafts := run(WithMetalHeadScreen())
		if !slices.Equal(picks, wantPicks) || !slices.EqualFunc(drafts, wantDrafts, slices.Equal[[]int]) {
			t.Fatalf("separate head %v: %v with drafts %v, want %v with %v", separate, picks, drafts, wantPicks, wantDrafts)
		}
	}
}
