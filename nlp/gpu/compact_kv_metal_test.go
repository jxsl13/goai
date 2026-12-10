//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestConcurrentCompactKVDecodeMatchesSerial(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	for _, test := range []struct {
		name       string
		width      int
		newDecoder func(*nlp.QuantLlama) (*Decoder, error)
	}{
		{"q8/64", 64, NewQuantQ8KV},
		{"q8/128", 128, NewQuantQ8KV},
		{"f16/128", 128, NewQuantF16KV},
	} {
		t.Run(test.name, func(t *testing.T) {
			checkConcurrentCompactKV(t, test.width, test.newDecoder)
		})
	}
}

func checkConcurrentCompactKV(t *testing.T, width int, makeDecoder func(*nlp.QuantLlama) (*Decoder, error)) {
	t.Helper()
	model := f16KVTestModel(t, nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 4 * width,
		Heads: 4, KVHeads: 1, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000})
	// Exercise separate QKV in the first layer and fused QKV in the second.
	weight := model.Blocks[0].Wv
	expanded, err := gguf.Dequantize(weight.Weight, weight.QT, weight.In*weight.Out)
	if err != nil {
		t.Fatal(err)
	}
	weight.Weight, err = gguf.Quantize(expanded, gguf.Q4_0)
	if err != nil {
		t.Fatal(err)
	}
	weight.QT = gguf.Q4_0

	newDecoder := func() *Decoder {
		d, err := makeDecoder(model)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		if d.ops.newDecodeRecorder == nil || d.blocks[0].wqkv != nil || d.blocks[1].wqkv == nil {
			t.Fatal("compact decoder did not select the expected recording routes")
		}
		return d
	}
	control, candidate := newDecoder(), newDecoder()
	previous := metal.SetConcurrentDecodeRecorder(false)
	defer metal.SetConcurrentDecodeRecorder(previous)
	for position := range 16 {
		metal.SetConcurrentDecodeRecorder(false)
		token := 1 + (position*17)%100
		want, err := control.Step(token, position)
		if err != nil {
			t.Fatal(err)
		}
		metal.SetConcurrentDecodeRecorder(true)
		got, err := candidate.Step(token, position)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("concurrent logits at position %d differed from serial decode", position)
		}
	}
}

func TestQuantQ8KVDecoderStorageAndAppend(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	model := f16KVTestModel(t, cfg)
	f16, err := NewQuantF16KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer f16.Release()
	q8, err := NewQuantQ8KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer q8.Release()
	if size := decoderCacheBytes(q8); size != decoderCacheBytes(f16)*17/32 {
		t.Fatalf("Q8 cache has %d bytes for %d half-cache bytes", size, decoderCacheBytes(f16))
	}
	const prefixRows = 32
	prompt := make([]int, prefixRows)
	for i := range prompt {
		prompt[i] = 1 + (i*29)%100
	}
	initialF16, err := f16.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	initialQ8, err := q8.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(initialQ8, initialF16) {
		t.Fatal("Q8 changed initial prefill logits")
	}
	position := prefixRows
	for _, tokens := range [][]int{{11}, {37, 59, 83}, prompt} {
		want, err := f16.StepN(tokens, position)
		if err != nil {
			t.Fatal(err)
		}
		got, err := q8.StepN(tokens, position)
		if err != nil {
			t.Fatal(err)
		}
		var diff2, ref2 float64
		for i, v := range want {
			difference := float64(got[i]) - float64(v)
			diff2 += difference * difference
			ref2 += float64(v) * float64(v)
		}
		if nrmse := math.Sqrt(diff2 / ref2); math.IsNaN(nrmse) || nrmse > 0.02 {
			t.Fatalf("Q8 normalized logit RMSE at position %d: %g", position, nrmse)
		}
		position += len(tokens)
	}
}
