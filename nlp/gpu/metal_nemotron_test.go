//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
)

func mappedNemotronFixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	weights, _, err := safetensors.LoadFile("../testdata/nemotron_hf.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.NemotronFromHF(weights, nlp.NemotronConfig{Heads: 4, KVHeads: 4, Eps: 1e-5, RopeBase: 10000, RotaryPct: 0.5, Ctx: 32})
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.NemotronToGGUF(model)
	return mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.Q8_0 })
}

func TestMappedNemotronMetal(t *testing.T) {
	raw := mappedNemotronFixture(t)
	memory, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	cpu, err := nlp.QuantNemotronFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	if memory.Batchable || memory.TrainedContext != 32 || memory.KVBytes(false) != int64(2*32*4*len(cpu.Blocks)) {
		t.Fatalf("unexpected memory plan: %+v", memory)
	}
	d, err := NewMetalFromGGUF(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.table != nil || d.mappedEmbed.Shape == nil || d.rotaryDim != 4 || !d.profiledRotary || !d.lnBias || !d.ffnReLU2 || d.Ctx() != 16 {
		t.Fatal("incorrect decoder configuration")
	}
	tokens := []int{3, 7, 1, 9, 4, 2, 8}
	cpuBackend, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpuBackend)
	want, err := cpu.Forward(ctx, tokens)
	if err != nil {
		t.Fatal(err)
	}
	check := func(row int, got []float32, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != cpu.Config.Vocab {
			t.Fatalf("logit count %d", len(got))
		}
		var maxDelta float64
		for i, v := range got {
			maxDelta = max(maxDelta, math.Abs(float64(v)-want.AtF64(row, i)))
		}
		t.Logf("row %d maximum absolute difference %.6g", row, maxDelta)
		if !(maxDelta < 0.003) {
			t.Fatal("Metal logits diverged")
		}
	}
	first, err := d.StepNLast(tokens[:3], 0)
	check(2, first, err)
	second, err := d.StepNLast(tokens[3:6], 3)
	check(5, second, err)
	last, err := d.Step(tokens[6], 6)
	check(6, last, err)
	last = slices.Clone(last)
	again, err := d.StepNLast(tokens, 0)
	check(6, again, err)
	if slices.Index(last, slices.Max(last)) != slices.Index(again, slices.Max(again)) {
		t.Fatal("split prefill changed the top token")
	}
}

// Greedy IDs from llama-server 10566 on bartowski's Mini 4B Instruct Q4_K_M.
func TestNemotronMini4BMetal(t *testing.T) {
	path := os.Getenv("GOAI_TEST_NEMOTRON_MINI_4B")
	if path == "" || !metal.Available() {
		t.Skip("requires Mini 4B Q4_K_M and Metal")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	profile, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if profile.Batchable || profile.KVBytes(false) != 128<<10 || profile.TrainedContext != 4096 {
		t.Fatalf("memory plan %+v", profile)
	}
	d, err := NewMetalFromGGUF(raw, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	for _, tc := range []struct{ prompt, want []int }{
		{[]int{1401, 5614, 1299, 6451, 1336}, []int{8045, 252327, 1627, 1336, 1647, 1276, 3361, 252337}},
		{[]int{8134, 108984, 1408}, []int{252303, 252334, 252927, 252336, 1300, 92187, 1408, 252303}},
	} {
		logits, err := d.StepNLast(tc.prompt, 0)
		for i, want := range tc.want {
			if err != nil {
				t.Fatal(err)
			}
			if got := slices.Index(logits, slices.Max(logits)); got != want {
				t.Fatalf("prompt %v token %d got %d want %d", tc.prompt, i, got, want)
			}
			if i+1 < len(tc.want) {
				logits, err = d.Step(want, len(tc.prompt)+i)
			}
		}
	}
}
