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

func f16KVTestModel(t *testing.T, cfg nlp.LlamaConfig) *nlp.QuantLlama {
	t.Helper()
	m, err := nlp.NewLlama(cfg, 17)
	if err != nil {
		t.Fatal(err)
	}
	qm, err := nlp.QuantizeLlama(m, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = qm.Close() })
	return qm
}

func decoderCacheBytes(d *Decoder) int {
	n := 0
	for _, b := range d.blocks {
		n += b.kC.(interface{ ByteLen() int }).ByteLen() + b.vC.(interface{ ByteLen() int }).ByteLen()
	}
	return n
}

func f16KVArgmax(x []float32) int {
	best := 0
	for i := 1; i < len(x); i++ {
		if x[i] > x[best] {
			best = i
		}
	}
	return best
}

func TestQuantF16KVDecoderStoragePathAndQuality(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 1, Layers: 2,
		Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}
	qm := f16KVTestModel(t, cfg)
	f32, err := NewQuant(qm)
	if err != nil {
		t.Fatal(err)
	}
	defer f32.Release()
	f16, err := NewQuantF16KV(qm)
	if err != nil {
		t.Fatal(err)
	}
	defer f16.Release()
	if f16.ops.newDecodeRecorder == nil {
		t.Fatal("dense quantized f16-KV Llama did not select the concurrent decode recorder")
	}

	if f32.kvStorage != kvF32 || f16.kvStorage != kvF16 {
		t.Fatalf("cache mode default=%v opt-in=%v, want f32/f16", f32.kvStorage, f16.kvStorage)
	}
	if got, want := decoderCacheBytes(f16), decoderCacheBytes(f32)/2; got != want {
		t.Fatalf("f16 KV cache bytes=%d, want exactly half of f32 (%d)", got, want)
	}

	prompt := make([]int, 32)
	for i := range prompt {
		prompt[i] = 1 + (i*29)%100
	}
	logits32, err := f32.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	logits16, err := f16.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	compare := func(pos int, got, want []float32) {
		t.Helper()
		var diff2, ref2 float64
		for i := range got {
			if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
				t.Fatalf("pos %d logit[%d] is non-finite: %g", pos, i, got[i])
			}
			d := float64(got[i] - want[i])
			diff2 += d * d
			ref2 += float64(want[i]) * float64(want[i])
		}
		nrmse := math.Sqrt(diff2 / math.Max(ref2, 1e-30))
		if nrmse > 2e-3 {
			t.Fatalf("pos %d normalized logit RMSE %.6g exceeds 2e-3", pos, nrmse)
		}
		if a, b := f16KVArgmax(got), f16KVArgmax(want); a != b {
			t.Fatalf("pos %d greedy token changed: f16=%d f32=%d (normalized RMSE %.6g)", pos, a, b, nrmse)
		}
	}
	compare(len(prompt)-1, logits16, logits32)

	// Non-initial StepN is the verification path used by speculative decoding. Unlike prompt
	// prefill, it must read the retained half cache while appending a multi-token window.
	verify := []int{11, 37, 59, 83}
	logits32, err = f32.StepNLast(verify, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	logits16, err = f16.StepNLast(verify, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	compare(len(prompt)+len(verify)-1, logits16, logits32)

	decodeStart := len(prompt) + len(verify)
	for pos := decodeStart; pos < decodeStart+8; pos++ {
		tok := 1 + (pos*31)%100
		logits32, err = f32.Step(tok, pos)
		if err != nil {
			t.Fatal(err)
		}
		logits16, err = f16.Step(tok, pos)
		if err != nil {
			t.Fatal(err)
		}
		compare(pos, logits16, logits32)
	}

	if !metal.RecorderProfilingAvailable() {
		t.Skip("Metal timestamp profiling unavailable")
	}
	_, profile, err := f16.ProfileMetalStep(7, decodeStart+8, 256)
	if err != nil {
		t.Fatal(err)
	}
	foundAppend, foundAttention := false, false
	for _, event := range profile.Events {
		foundAppend = foundAppend || event.Label == "kv.f32_to_f16_pair" ||
			event.Label == "rope.f16kv.append" || event.Label == "rope_pair.f16kv.append"
		foundAttention = foundAttention || strings.HasPrefix(event.Label, "mha.f16kv.")
	}
	if !foundAppend || !foundAttention {
		t.Fatalf("end-to-end profile did not prove f16 append+attention: append=%v attention=%v events=%+v", foundAppend, foundAttention, profile.Events)
	}
}

func TestConcurrentMetalDecodeMatchesEstablishedRecorderBitwise(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 1, Layers: 2,
		Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}
	qm := f16KVTestModel(t, cfg)
	control, err := NewQuantF16KV(qm)
	if err != nil {
		t.Fatal(err)
	}
	defer control.Release()
	candidate, err := NewQuantF16KV(qm)
	if err != nil {
		t.Fatal(err)
	}
	defer candidate.Release()
	if control.ops.newDecodeRecorder == nil || candidate.ops.newDecodeRecorder == nil {
		t.Fatal("eligible decoder did not retain the concurrent-recorder factory")
	}

	previous := metal.SetConcurrentDecodeRecorder(false)
	defer metal.SetConcurrentDecodeRecorder(previous)
	const steps = 24
	want := make([][]uint32, steps)
	wantBits := make([]uint32, steps*cfg.Vocab)
	for pos := range steps {
		logits, err := control.Step(1+(pos*17)%100, pos)
		if err != nil {
			t.Fatal(err)
		}
		want[pos] = wantBits[pos*cfg.Vocab : (pos+1)*cfg.Vocab : (pos+1)*cfg.Vocab]
		for i, value := range logits {
			want[pos][i] = math.Float32bits(value)
		}
	}

	metal.SetConcurrentDecodeRecorder(true)
	for pos := range steps {
		logits, err := candidate.Step(1+(pos*17)%100, pos)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range logits {
			if got := math.Float32bits(value); got != want[pos][i] {
				t.Fatalf("pos=%d logit=%d bits=%08x want %08x", pos, i, got, want[pos][i])
			}
		}
	}
}

func TestQuantF16KVRejectsUnsupportedHeadDimension(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 64, Ctx: 16, Dim: 64, Heads: 8, KVHeads: 2, Layers: 1,
		Hidden: 192, Eps: 1e-5, RopeBase: 10000,
	}
	qm := f16KVTestModel(t, cfg)
	dec, err := NewQuantF16KV(qm)
	if dec != nil {
		dec.Release()
	}
	if err == nil || !strings.Contains(err.Error(), "head dimension 64") {
		t.Fatalf("NewQuantF16KV error=%v, want explicit head-dimension rejection", err)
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
