//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func TestLFM2MetalCausalChunksAndReset(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := metalLFM2Fixture(t)
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	cpu := model.(interface {
		Forward(*backend.Context, []int) (*tensor.Tensor, error)
	})
	dec, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	for _, tokens := range [][]int{{1, 21, 33, 47, 6, 9, 52, 48, 16, 5, 15, 11, 12, 35, 40, 35, 1}, {18, 30, 60, 12, 37, 5, 2}} {
		want, err := cpu.Forward(backend.NewContext().WithBackend(backend.Reference()), tokens)
		if err != nil {
			t.Fatal(err)
		}
		vocab := want.Shape()[1]
		pos := 0
		for _, span := range []int{1, 3, 2, 5, 9} {
			end := min(len(tokens), pos+span)
			if end == pos {
				break
			}
			got, err := dec.StepN(tokens[pos:end], pos)
			if err != nil {
				t.Fatal(err)
			}
			checkLFM2Logits(t, got, want.Storage().F32()[pos*vocab:end*vocab], pos)
			pos = end
		}
		got, err := dec.StepNLast(tokens, 0)
		if err != nil {
			t.Fatal(err)
		}
		checkLFM2Logits(t, got, want.Storage().F32()[(len(tokens)-1)*vocab:], len(tokens)-1)
	}
	// Cross the production prompt chunk size with both attention and
	// convolution histories already populated.
	long, err := NewMetalFromGGUF(raw, lfm2PrefillRows+16)
	if err != nil {
		t.Fatal(err)
	}
	defer long.Release()
	tokens := make([]int, lfm2PrefillRows+7)
	for i := range tokens {
		tokens[i] = (i*13 + 19) % 64
	}
	want, err := cpu.Forward(backend.NewContext().WithBackend(backend.Reference()), tokens)
	if err != nil {
		t.Fatal(err)
	}
	got, err := long.StepNLast(tokens, 0)
	if err != nil {
		t.Fatal(err)
	}
	checkLFM2Logits(t, got, want.Storage().F32()[(len(tokens)-1)*64:], len(tokens)-1)

}

func checkLFM2Logits(t *testing.T, got, want []float32, pos int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("position %d: Metal gave %d logits, want %d", pos, len(got), len(want))
	}
	for i, x := range want {
		if diff := math.Abs(float64(got[i])-float64(x)) / math.Max(1, math.Abs(float64(x))); math.IsNaN(diff) || diff > 0.008 {
			t.Fatalf("position %d logit %d: Metal=%g CPU=%g", pos, i, got[i], x)
		}
	}
}

func metalLFM2Fixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	const dim, vocab, heads, hidden, taps, layers = 64, 64, 1, 96, 3, 3
	meta := map[string]any{
		"general.architecture": "lfm2", "lfm2.embedding_length": uint32(dim), "lfm2.context_length": uint32(lfm2PrefillRows + 16),
		"lfm2.attention.head_count": uint32(heads), "lfm2.attention.head_count_kv": []any{uint32(0), uint32(1), uint32(0)},
		"lfm2.feed_forward_length": uint32(hidden), "lfm2.shortconv.l_cache": uint32(taps), "lfm2.block_count": uint32(layers),
		"lfm2.attention.layer_norm_rms_epsilon": float32(1e-5), "lfm2.rope.freq_base": float32(1e6),
	}
	weights := make(map[string]*tensor.Tensor)
	add := func(name string, shape tensor.Shape, mean, scale float64) {
		w := tensor.New(tensor.F32, shape)
		phase := float64(len(weights) + 1)
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(mean + scale*math.Sin(float64(i)*1.13+phase))
		}
		weights[name] = w
	}
	add("token_embd.weight", tensor.Shape{vocab, dim}, 0, 0.12)
	add("token_embd_norm.weight", tensor.Shape{dim}, 1, 0.1)
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_norm.weight", tensor.Shape{dim}, 1, 0.1)
		add(p+"ffn_norm.weight", tensor.Shape{dim}, 1, 0.1)
		add(p+"ffn_gate.weight", tensor.Shape{hidden, dim}, 0, 0.08)
		add(p+"ffn_up.weight", tensor.Shape{hidden, dim}, 0, 0.08)
		add(p+"ffn_down.weight", tensor.Shape{dim, hidden}, 0, 0.08)
		if i == 1 {
			for _, name := range []string{"attn_q", "attn_k", "attn_v", "attn_output"} {
				add(p+name+".weight", tensor.Shape{dim, dim}, 0, 0.07)
			}
			add(p+"attn_q_norm.weight", tensor.Shape{dim}, 1, 0.2)
			add(p+"attn_k_norm.weight", tensor.Shape{dim}, 1, 0.2)
		} else {
			add(p+"shortconv.conv.weight", tensor.Shape{dim, taps}, 0, 0.3)
			add(p+"shortconv.in_proj.weight", tensor.Shape{3 * dim, dim}, 0, 0.07)
			add(p+"shortconv.out_proj.weight", tensor.Shape{dim, dim}, 0, 0.07)
		}
	}
	path := filepath.Join(t.TempDir(), "lfm2.gguf")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	err = gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: weights}, nil)
	if closeErr := file.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	return raw
}
