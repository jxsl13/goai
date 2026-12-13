package nlp

import (
	"math"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func inkling2DecodeFixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	const dim, vocab, padded, layers, experts, hidden, relative, taps, rank = 8, 24, 28, 4, 3, 5, 4, 3, 2
	const heads, kvHeads, headDim = 24, 8, 128
	const qWidth, kvWidth = heads * headDim, kvHeads * headDim
	meta := inkling2MiniMetadata()
	const prefix = inkling2Architecture + "."
	for key, value := range map[string]uint32{
		"context_length": 16, "embedding_length": dim, "block_count": layers,
		"vocab_size": padded, "vocab_size_unpadded": vocab, "expert_count": experts,
		"loop.start": 1, "loop.end": 3, "loop.count": 3, "loop.gate_rank": rank,
		"attn_res.block_size": 1, "shortconv.l_cache": taps, "attention.sliding_window": 3,
		"attention.relative_length": relative, "attention.relative_extent": 4, "attention.log_scale_floor": 3,
		"expert_feed_forward_length": hidden, "expert_used_count": 2,
		"attention.head_count": heads, "attention.head_count_kv": kvHeads,
	} {
		meta[prefix+key] = value
	}
	meta[prefix+"attention.sliding_window_pattern"] = []any{true, false, true, false}
	weights := make(map[string]gguf.QuantTensor)
	seed := uint32(19)
	put := func(name string, shape ...int) {
		t.Helper()
		values := tensor.New(tensor.F32, tensor.Shape(shape))
		for i := range values.Storage().F32() {
			seed = 1664525*seed + 1013904223
			v := float32(int32(seed>>16)-32768) / 131072
			if len(shape) == 1 {
				v += 0.9
			}
			values.Storage().F32()[i] = v
		}
		data, err := gguf.Quantize(values, gguf.F32)
		if err != nil {
			t.Fatal(err)
		}
		weights[name] = gguf.QuantTensor{Data: data, GGType: uint32(gguf.F32), Shape: tensor.Shape(shape)}
	}
	put("token_embd.weight", padded, dim)
	put("output.weight", padded, dim)
	for _, key := range []string{"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"} {
		put(key, dim)
	}
	for layer := range layers {
		p := "blk." + strconv.Itoa(layer) + "."
		put(p+"attn_q.weight", qWidth, dim)
		put(p+"attn_gate.weight", qWidth, dim)
		put(p+"attn_k.weight", kvWidth, dim)
		put(p+"attn_v.weight", kvWidth, dim)
		put(p+"attn_output.weight", dim, qWidth)
		put(p+"attn_sink_proj.weight", heads, dim)
		put(p+"attn_rel.weight", heads*relative, dim)
		put(p+"attn_q_clip.weight", heads, headDim)
		put(p+"attn_rel_clip.weight", heads, relative)
		put(p+"attn_k_conv.weight", kvWidth, taps)
		put(p+"attn_v_conv.weight", kvWidth, taps)
		put(p+"attn_post_conv.weight", dim, taps)
		put(p+"ffn_post_conv.weight", dim, taps)
		put(p+"ffn_res_query.weight", dim)
		put(p+"ffn_norm.weight", dim)
		put(p+"ffn_gate_inp.weight", experts, dim)
		put(p+"ffn_gate_up_exps.weight", experts, 2*hidden, dim)
		put(p+"ffn_down_exps.weight", experts, dim, hidden)
		put(p+"exp_probs_b.bias", experts)
		put(p+"ffn_gate_up_exps.scale", experts)
		put(p+"ffn_down_exps.scale", experts)
		if layer%2 == 0 {
			put(p+"attn_norm.weight", dim)
			put(p+"attn_rel_bias.weight", 3, relative)
			if layer > 0 {
				put(p+"attn_res_query.weight", dim)
			}
		} else {
			for _, channel := range []string{"q", "k", "v"} {
				put(p+"attn_"+channel+"_inp_norm.weight", dim)
			}
			put(p+"attn_rel_bias.weight", 4, relative)
			put(p+"attn_res_query.weight", 3, dim)
			put(p+"attn_k_conv_proj.weight", kvHeads*taps, dim)
			put(p+"attn_v_conv_proj.weight", kvHeads*taps, dim)
		}
		if layer == 1 || layer == 2 {
			put(p+"loop_msg_query.weight", 4, dim)
			for _, channel := range []string{"q", "k", "v", "ffn"} {
				name := p + "loop_" + channel + "_ctrl_"
				put(name+"down.weight", rank, 2*dim)
				put(name+"gain.weight", dim, rank)
				put(name+"forget.weight", dim, rank)
			}
		}
	}
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Metadata: meta, Tensors: weights}}
}

func TestInkling2CPUDecode(t *testing.T) {
	raw := inkling2DecodeFixture(t)
	loaded, err := QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	m := loaded.(*quantInkling2)
	if len(m.output.Data) != m.layout.vocab*m.layout.dim*4 {
		t.Fatal("padded output rows were not removed")
	}
	a, b := m.newDecode(), m.newDecode()
	prefix := []int{1, 7, 3, 14, 2}
	// Captured with llama.cpp b13171 on this fixture, CPU only, flash attention disabled.
	greedy := []int{13, 0, 13, 9, 20, 9}
	logprobs := []float64{-2.3894269466, -2.6704978943, -2.6242518425, -2.7300486565, -2.4086976051, -2.6080667973}
	check := func(pos int, logits []float64) {
		t.Helper()
		token := Greedy().SampleWithHistory(logits, nil)
		if token != greedy[pos] {
			t.Fatalf("position %d: greedy token %d, want %d", pos, token, greedy[pos])
		}
		peak, mass := logits[token], 0.0
		for _, value := range logits {
			mass += math.Exp(value - peak)
		}
		if delta := math.Abs(-math.Log(mass) - logprobs[pos]); !(delta <= 2e-4) {
			t.Fatalf("position %d: top-one logprob differs by %g", pos, delta)
		}
	}
	for i, id := range prefix {
		logits, err := m.decode(a, id, true)
		if err != nil {
			t.Fatal(err)
		}
		check(i, logits)
		if _, err := m.decode(b, id, false); err != nil {
			t.Fatal(err)
		}
	}
	for _, visit := range m.layout.visits {
		layer := m.layout.physical[visit.layer]
		rows := len(prefix)
		if layer.window > 0 {
			rows = min(rows, layer.window)
		}
		want := rows * layer.kvHeads * layer.headDim
		if got := len(a.states[visit.cacheSlot].key); got != want {
			t.Fatalf("slot %d has %d cache values, want %d", visit.cacheSlot, got, want)
		}
	}
	const last = 9
	want, err := m.decode(a, last, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(want) != m.layout.vocab {
		t.Fatalf("got %d logits", len(want))
	}
	check(len(prefix), want)
	for _, v := range want {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("invalid logit %g", v)
		}
	}
	// Use a stale K convolution window only on the second application of layer 1.
	b.states[m.layout.layers].conv[0][7] += 10
	changed, err := m.decode(b, last, true)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(changed, want) {
		t.Fatal("changing one loop visit's convolution history did not change logits")
	}
	prompt := append(slices.Clone(prefix), last)
	decoded, err := m.Generate(prompt, 1, Greedy())
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded) != len(prompt)+1 || decoded[len(prompt)] != Greedy().SampleWithHistory(want, prompt) {
		t.Fatalf("normal generation did not sample the reference logits: %v", decoded)
	}
}

func TestInkling2ConvolutionTapOrder(t *testing.T) {
	var state []float32
	weights := []float32{2, 3, 5}
	dynamic := []float32{7, 11, 13}
	inkling2Conv(&state, []float32{1}, weights, dynamic, 0, 3, 1)
	inkling2Conv(&state, []float32{2}, weights, dynamic, 1, 3, 1)
	for pos := 2; pos < 5; pos++ {
		current := float32(pos + 1)
		got := inkling2Conv(&state, []float32{current}, weights, dynamic, pos, 3, 1)[0]
		want := (13*current + 14*(current-1) + 15*(current-2)) / float32(math.Sqrt(7))
		if math.Abs(float64(got-want)) > 1e-5 {
			t.Fatalf("pos %d: convolution %g, want %g", pos, got, want)
		}
	}
}
