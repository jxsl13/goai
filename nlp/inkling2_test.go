package nlp

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp/internal/inkling2test"
)

func TestInkling2CPUDecode(t *testing.T) {
	raw := inkling2test.Fixture(t, false)
	loaded, err := QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer loaded.Close()
	m := loaded.(*quantInkling2)
	if len(m.Output.Data) != m.Layout.Vocab*m.Layout.Dim*4 {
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
	for _, visit := range m.Layout.Visits {
		layer := m.Layout.Physical[visit.Layer]
		rows := len(prefix)
		if layer.Window > 0 {
			rows = min(rows, layer.Window)
		}
		want := rows * layer.KVHeads * layer.HeadDim
		if got := len(a.states[visit.CacheSlot].key); got != want {
			t.Fatalf("slot %d has %d cache values, want %d", visit.CacheSlot, got, want)
		}
	}
	const last = 9
	want, err := m.decode(a, last, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(want) != m.Layout.Vocab {
		t.Fatalf("got %d logits", len(want))
	}
	check(len(prefix), want)
	for _, v := range want {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("invalid logit %g", v)
		}
	}
	// Use a stale K convolution window only on the second application of layer 1.
	b.states[m.Layout.Layers].conv[0][7] += 10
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
