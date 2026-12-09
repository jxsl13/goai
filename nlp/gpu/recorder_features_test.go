package gpu

import (
	"errors"
	"strings"
	"testing"
)

// The embedded nil recorder makes an unexpected dispatch immediately visible.
type baseFeatureRecorder struct {
	recorder
	freed int
}

func (r *baseFeatureRecorder) Free() { r.freed++ }

type partialFeatureRecorder struct {
	*baseFeatureRecorder
	rotated int
}

func (r *partialFeatureRecorder) RoPEPartialPair(_, _ buffer, _, _, _, _, _, _, _, rotary, _ int, _ float32) error {
	r.rotated = rotary
	return nil
}

func TestModelRecorderRejectsMissingFeaturesBeforeRecording(t *testing.T) {
	for _, tc := range []struct {
		name    string
		model   Decoder
		feature string
	}{
		{"partial rotary", Decoder{rotaryDim: 2, dk: 4}, "partial-rotary RoPE"},
		{"capped attention", Decoder{attnCap: 1}, "attention-logit soft-cap"},
		{"ALiBi", Decoder{aliBiSlopes: &gptStorageBuffer{}}, "ALiBi attention"},
		{"rectangular attention", Decoder{mla: true}, "rectangular MLA attention"},
		{"expert routing", Decoder{moe: true}, "MoE routing"},
		{"Mamba", Decoder{mamba: true}, "SSM step"},
		{"Jamba", Decoder{jamba: true}, "SSM step"},
		{"Mamba-2", Decoder{mamba2: true}, "SSD step"},
		{"RWKV", Decoder{rwkv: true}, "WKV step"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &baseFeatureRecorder{}
			d := tc.model
			d.ops = backendOps{name: "test-device", newRecorder: func() (recorder, error) { return r, nil }}
			got, err := d.encodeStep(0, true)
			if got != nil || !errors.Is(err, errors.ErrUnsupported) || !strings.Contains(err.Error(), tc.feature) || !strings.Contains(err.Error(), d.ops.name) {
				t.Fatalf("recorder = %v, error = %v; want unsupported %s on %s", got, err, tc.feature, d.ops.name)
			}
			if r.freed != 1 {
				t.Fatalf("recorder freed %d times, want 1", r.freed)
			}
		})
	}
}

func TestModelRecorderBindsOnlyRequiredFeatures(t *testing.T) {
	r := &baseFeatureRecorder{}
	d := Decoder{dk: 4, rotaryDim: 4}
	if _, err := d.modelRecorders(r); err != nil {
		t.Fatalf("dense recorder: %v", err)
	}
	d.noRope = true
	d.rotaryDim = 2
	if _, err := d.modelRecorders(r); err != nil {
		t.Fatalf("NoPE recorder: %v", err)
	}
	d.noRope = false
	p := &partialFeatureRecorder{baseFeatureRecorder: r}
	features, err := d.modelRecorders(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.ropeQK(p, features.partial, nil, nil, 1, 16, 3); err != nil || p.rotated != 2 {
		t.Fatalf("partial rotary width = %d, error = %v", p.rotated, err)
	}
}

func TestT5SessionRequiresBiasAttentionBeforeKVProjection(t *testing.T) {
	r := &baseFeatureRecorder{}
	d := T5Decoder{dim: 1, ops: backendOps{name: "test-device", newRecorder: func() (recorder, error) { return r, nil }}}
	if s, err := d.newSession([]float32{1}, 1, 1); s != nil || !errors.Is(err, errors.ErrUnsupported) || !strings.Contains(err.Error(), "per-head bias attention") {
		t.Fatalf("session = %v, error = %v; want unsupported T5 attention", s, err)
	}
	if r.freed != 1 {
		t.Fatalf("recorder freed %d times, want 1", r.freed)
	}
}
