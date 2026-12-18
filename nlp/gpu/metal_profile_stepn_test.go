//go:build darwin && cgo

package gpu

import (
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

// A prefill chunk profile must time the same work as an ordinary StepNLast and
// cover it with one command buffer.
func TestProfileMetalStepNTimesOnePrefillChunk(t *testing.T) {
	if !metal.Available() || !metal.RecorderProfilingAvailable() {
		t.Skip("Metal timestamp profiling unavailable")
	}
	cfg := nlp.LlamaConfig{
		Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 1, Layers: 2,
		Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}
	dec, err := NewQuantF16KV(f16KVTestModel(t, cfg))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()
	prompt := make([]int, 40)
	for i := range prompt {
		prompt[i] = 1 + (i*37)%100
	}
	want, err := dec.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, profile, err := dec.ProfileMetalStepN(prompt, 0, 512)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("profiled prefill logits differ from StepNLast")
	}
	if profile.OmittedOverflow != 0 || profile.CommandDuration <= 0 {
		t.Fatalf("incomplete profile: %d overflowed, command %v", profile.OmittedOverflow, profile.CommandDuration)
	}
	attention := false
	for _, event := range profile.Events {
		attention = attention || strings.HasPrefix(event.Label, "mha.")
	}
	if !attention {
		t.Fatalf("profile has no attention dispatch: %+v", profile.Events)
	}
	if _, _, err := dec.ProfileMetalStepN(prompt, cfg.Ctx-len(prompt)+1, 512); err == nil {
		t.Fatal("chunk past the context was accepted")
	}
}
