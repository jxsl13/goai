//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

func TestQuantMixtralMetalReportsIndexedDecode(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU reference backend unavailable")
	}
	prev := backend.Preference()
	backend.SetPreference(backend.CPU)
	defer backend.SetPreference(prev...)
	const vocab = 128
	cfg := nlp.MixtralConfig{Vocab: vocab, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 256, Experts: 8, TopK: 2, Eps: 1e-5, RopeBase: 10000}
	m, err := nlp.NewMixtral(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.QuantizeMixtral(m, gguf.Q4_K)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	// Exact ties in the first router exercise expert-index tie breaking.
	clear(model.Blocks[0].MoE.Router.Storage().F32())
	// Cover indexed Q6_K gate/up against a Q4_K down projection alongside the grouped Q4_K layer.
	for _, expert := range model.Blocks[1].MoE.Experts {
		for _, w := range []*nn.QuantLinear{expert.Gate, expert.Up} {
			decoded, err := gguf.Dequantize(w.Weight, w.QT, w.In*w.Out)
			if err != nil {
				t.Fatal(err)
			}
			w.Weight, err = gguf.Quantize(decoded, gguf.Q6_K)
			if err != nil {
				t.Fatal(err)
			}
			w.QT = gguf.Q6_K
		}
	}

	dec, err := NewQuantMixtralMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()
	if dec.kvStorage != kvF16 {
		t.Fatal("64-wide sparse decoder did not allocate its half KV cache")
	}

	// 64 prompt rows exercise GPU expert grouping. The later append and
	// decode both use the indexed small-batch path.
	prompt := make([]int, 64)
	for i := range prompt {
		prompt[i] = (1 + i*29) % vocab
	}
	allTokens := append(slices.Clone(prompt), 7, 9, 13)
	want, err := model.Forward(backend.NewContext().WithBackend(cpu), allTokens)
	if err != nil {
		t.Fatal(err)
	}
	compare := func(pos int, logits []float32) {
		t.Helper()
		var difference, reference float64
		for i, got := range logits {
			expected := float64(want.Storage().F32()[pos*vocab+i])
			delta := float64(got) - expected
			difference += delta * delta
			reference += expected * expected
		}
		nrmse := math.Sqrt(difference / reference)
		if math.IsNaN(nrmse) || nrmse > 0.003 {
			t.Fatalf("Metal quantized Mixtral NRMSE at row %d: %g", pos, nrmse)
		}
	}
	old := dec.ops.newRecorder
	var prefill backend.RecorderProfile
	if metal.RecorderProfilingAvailable() {
		dec.ops.newRecorder = func() (recorder, error) {
			return dec.ops.newProfilingRecorder(512, &prefill)
		}
	}
	logits, err := dec.StepN(prompt, 0)
	dec.ops.newRecorder = old
	if err != nil {
		t.Fatal(err)
	}
	if metal.RecorderProfilingAvailable() {
		grouped := 0
		for _, event := range prefill.Events {
			if event.Label == "moe.grouped_mm" {
				grouped++
			}
		}
		if grouped != 3 {
			t.Fatalf("got %d grouped matrix dispatches for the Q4_K layer", grouped)
		}
	}
	compare(0, logits)
	logits, err = dec.StepN(allTokens[len(prompt):len(allTokens)-1], len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	compare(len(prompt), logits)

	at := len(allTokens) - 1
	if !metal.RecorderProfilingAvailable() {
		logits, err := dec.Step(allTokens[at], at)
		if err != nil {
			t.Fatal(err)
		}
		compare(at, logits)
		return
	}
	logits, profile, err := dec.ProfileMetalStep(allTokens[at], at, 512)
	if err != nil {
		t.Fatal(err)
	}
	compare(at, logits)
	gateUp := 0
	for _, event := range profile.Events {
		if event.Label == "moe.gate_up" {
			gateUp++
		}
	}
	if gateUp != cfg.Layers {
		t.Fatalf("got %d gate/up dispatches for %d MoE layers", gateUp, cfg.Layers)
	}
}

func TestQuantMixtralMetalMappedGGUF(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	m, err := nlp.NewMixtral(nlp.MixtralConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: 256, Experts: 4, TopK: 2, Eps: 1e-5, RopeBase: 10000}, 19)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.MixtralToGGUF(m)
	types := make(map[string]gguf.QuantType)
	for name, tensor := range tensors {
		if tensor.Ndim() >= 2 && name != "token_embd.weight" && !strings.HasSuffix(name, "ffn_gate_inp.weight") {
			types[name] = gguf.Q4_K
		}
	}
	file, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	writeErr := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, types)
	closeErr := file.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
	raw, err := gguf.OpenRaw(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantMixtralFromMappedGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	rawGate := raw.Tensors["blk.0.ffn_gate_exps.weight"].Data
	if &model.Blocks[0].MoE.Experts[0].Gate.Weight[0] != &rawGate[0] {
		t.Fatal("GGUF constructor copied the expert bank")
	}
	uploaded, err := NewQuantMixtralMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer uploaded.Release()
	mapped, err := NewQuantMixtralMetalFromGGUF(raw, 48)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Release()
	if mapped.Ctx() != 48 {
		t.Fatalf("mapped context is %d, want 48", mapped.Ctx())
	}
	prompt := []int{1, 21, 76, 43}
	want, err := uploaded.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := mapped.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("mapped and uploaded experts produced different logits")
	}
}
