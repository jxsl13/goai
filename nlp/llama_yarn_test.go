package nlp

import (
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// ggmlYaRN rotates one split-half head the way ggml's rope_yarn does with
// llama.cpp's YaRN context parameters: the angle blends interpolation and
// extrapolation by a ramp over the correction dims, and the result is scaled
// by the attention magnitude llama-context leaves after cancelling ggml's own.
func ggmlYaRN(x []float64, pos int, base float64, y YaRNScaling) []float64 {
	d := len(x)
	half := d / 2
	corr := func(rot float64) float64 {
		return float64(d) * math.Log(float64(y.OrigCtx)/(rot*2*math.Pi)) / (2 * math.Log(base))
	}
	low := math.Max(0, math.Floor(corr(y.BetaFast)))
	high := math.Min(float64(d-1), math.Ceil(corr(y.BetaSlow)))
	mscale := y.AttnFactor * (0.1*math.Log(y.Factor) + 1)
	out := make([]float64, d)
	for i := range half {
		extrap := float64(pos) * math.Pow(base, -float64(2*i)/float64(d))
		interp := extrap / y.Factor
		ramp := 1 - math.Min(1, math.Max(0, (float64(i)-low)/math.Max(0.001, high-low)))
		theta := interp*(1-ramp) + extrap*ramp
		c, s := math.Cos(theta)*mscale, math.Sin(theta)*mscale
		out[i] = x[i]*c - x[i+half]*s
		out[i+half] = x[i]*s + x[i+half]*c
	}
	return out
}

// TestLlamaYaRNMatchesGGML checks the YaRN rotation and attention magnitude
// a llama-family config applies against ggml's formula, at positions inside
// and far beyond the original context, for every correction band.
func TestLlamaYaRNMatchesGGML(t *testing.T) {
	const heads, d = 2, 128
	y := YaRNScaling{Factor: 4, OrigCtx: 4096, BetaFast: 32, BetaSlow: 1, AttnFactor: 1.25}
	cfg := LlamaConfig{RopeBase: 1e6, RopeScale: 4, YaRN: &y}
	ctx := backend.NewContext()
	for _, pos := range []int{0, 7, 4095, 15000} {
		x := tensor.New(tensor.F64, tensor.Shape{1, heads * d})
		in := make([]float64, heads*d)
		for i := range in {
			in[i] = math.Sin(float64(i)*0.37 + float64(pos))
			x.SetF64(in[i], 0, i)
		}
		got, err := backend.Execute(ctx, backend.OpRoPE, []*tensor.Tensor{x}, cfg.RoPE(heads, pos))
		if err != nil {
			t.Fatal(err)
		}
		m := cfg.RoPEMagnitude()
		for h := range heads {
			want := ggmlYaRN(in[h*d:(h+1)*d], pos, cfg.RopeBase, y)
			for i, w := range want {
				if g := got[0].AtF64(0, h*d+i) * m; math.Abs(g-w) > 1e-9 {
					t.Fatalf("pos %d head %d [%d]: %.12g, ggml %.12g", pos, h, i, g, w)
				}
			}
		}
	}
	// The rotated q and k each carry m, so the logits carry m².
	m := y.AttnFactor * (1 + 0.1*math.Log(y.Factor))
	if got := cfg.attnScale(); math.Abs(got-m*m) > 1e-15 {
		t.Errorf("attention scale %g, want %g", got, m*m)
	}
	cfg.AttentionMult, cfg.Dim, cfg.Heads = 0.5, heads*d, heads
	if got, want := cfg.attnScale(), 0.5*math.Sqrt(d)*m*m; math.Abs(got-want) > 1e-12 {
		t.Errorf("Granite attention scale %g, want %g", got, want)
	}
}

func TestGGUFYaRN(t *testing.T) {
	const p = "qwen3.rope.scaling."
	meta := func(kv ...any) map[string]any {
		m := map[string]any{p + "type": "yarn", p + "factor": float32(4)}
		for i := 0; i < len(kv); i += 2 {
			m[kv[i].(string)] = kv[i+1]
		}
		return m
	}
	y, err := ggufYaRN("qwen3", meta(), 40960)
	if err != nil {
		t.Fatal(err)
	}
	if *y != (YaRNScaling{Factor: 4, OrigCtx: 40960, BetaFast: 32, BetaSlow: 1, AttnFactor: 1}) {
		t.Errorf("defaults %+v", *y)
	}
	y, err = ggufYaRN("qwen3", meta(p+"original_context_length", uint32(32768), p+"yarn_beta_fast", float32(16),
		p+"yarn_beta_slow", float32(2), p+"attn_factor", float32(0.5), p+"yarn_ext_factor", float32(1)), 131072)
	if err != nil {
		t.Fatal(err)
	}
	if *y != (YaRNScaling{Factor: 4, OrigCtx: 32768, BetaFast: 16, BetaSlow: 2, AttnFactor: 0.5}) {
		t.Errorf("explicit %+v", *y)
	}
	for _, m := range []map[string]any{
		{p + "type": "linear", p + "factor": float32(4)},
		{p + "type": "yarn", p + "factor": float32(1)},
		{p + "type": "yarn"},
	} {
		if y, err := ggufYaRN("qwen3", m, 4096); y != nil || err != nil {
			t.Errorf("%v: %+v, %v; want no YaRN", m, y, err)
		}
	}
	for _, tc := range []struct {
		meta map[string]any
		want string
	}{
		{meta(p+"yarn_ext_factor", float32(0.5)), "extrapolation factor"},
		{meta(p+"yarn_log_multiplier", float32(0.1)), "log multiplier"},
		{meta(p+"yarn_beta_fast", float32(1)), "invalid qwen3 GGUF YaRN parameters"},
		{meta(p+"factor", float32(-2)), "invalid qwen3 GGUF YaRN scaling factor"},
		{meta(p+"original_context_length", int32(-1)), "qwen3.rope.scaling.original_context_length"},
	} {
		if _, err := ggufYaRN("qwen3", tc.meta, 4096); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: error %v, want %q", tc.meta, err, tc.want)
		}
	}
}

// A YaRN model exported to GGUF loads back with the same scaling, for every
// llama-family exporter, and YaRN takes precedence over a linear factor.
func TestYaRNGGUFRoundTrip(t *testing.T) {
	y := YaRNScaling{Factor: 4, OrigCtx: 8, BetaFast: 16, BetaSlow: 2, AttnFactor: 0.5}
	m, err := NewLlama(LlamaConfig{
		Vocab: 12, Ctx: 32, Dim: 8, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 16, Eps: 1e-5, RopeBase: 10000,
		RopeScale: 3, YaRN: &y,
	}, 5)
	if err != nil {
		t.Fatal(err)
	}
	for _, export := range []struct {
		arch string
		to   func(*Llama) (map[string]any, map[string]*tensor.Tensor)
	}{{"llama", LlamaToGGUF}, {"qwen2", Qwen2ToGGUF}, {"qwen3", Qwen3ToGGUF}} {
		meta, _ := export.to(m)
		cfg, err := llamaCfgFromGGUFMeta(export.arch, meta)
		if err != nil {
			t.Fatalf("%s: %v", export.arch, err)
		}
		if cfg.YaRN == nil || *cfg.YaRN != y || cfg.RopeScale != 0 {
			t.Errorf("%s: YaRN %+v, linear %g; want %+v and no linear factor", export.arch, cfg.YaRN, cfg.RopeScale, y)
		}
	}
	// Unset bounds and magnitude export as llama.cpp's defaults.
	m.Config.YaRN = &YaRNScaling{Factor: 2, OrigCtx: 16}
	meta, _ := LlamaToGGUF(m)
	cfg, err := llamaCfgFromGGUFMeta("llama", meta)
	if err != nil {
		t.Fatal(err)
	}
	if *cfg.YaRN != (YaRNScaling{Factor: 2, OrigCtx: 16, BetaFast: 32, BetaSlow: 1, AttnFactor: 1}) {
		t.Errorf("defaults %+v", *cfg.YaRN)
	}
}
