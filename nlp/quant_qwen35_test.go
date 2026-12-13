package nlp_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

func TestQuantQwen38PackedProjections(t *testing.T) {
	open := func(packed bool) *nlp.QuantQwen35 {
		t.Helper()
		raw, err := gguf.OpenRawModel(testutil.WriteQwen38GGUF(t, packed))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { raw.Close() })
		m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	split, packed := open(false), open(true)
	wantState, gotState := split.NewDecodeState(), packed.NewDecodeState()
	ctx := nlp.NewQuantProjectionContext(packed.Out)
	for pos, token := range []int{3, 17, 42, 5, 63, 0, 29, 11} {
		want, err := split.DecodeStep(ctx, wantState, token)
		if err != nil {
			t.Fatal(err)
		}
		got, err := packed.DecodeStep(ctx, gotState, token)
		if err != nil {
			t.Fatal(err)
		}
		for i, w := range want {
			if !(math.Abs(float64(got[i]-w)) <= 1e-5*max(1, math.Abs(float64(w)))) {
				t.Fatalf("pos %d logit %d: packed %g, split %g", pos, i, got[i], w)
			}
		}
	}
}

func openQwen35Fixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw
}

func TestQuantQwen35FromGGUF(t *testing.T) {
	raw := openQwen35Fixture(t)
	checkQuantGGUFDispatch[*nlp.QuantQwen35](t, raw.RawFile)
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	f, c := testutil.Qwen35Fixture, m.Config
	if c.Vocab != f.Vocab || c.Dim != f.Dim || c.HeadDim != f.HeadDim || c.RopeDim != f.RopeDim ||
		c.KeyHeads != f.KeyHeads || c.ValueHeads != f.ValueHeads || c.StateDim != f.StateDim {
		t.Fatalf("config %+v does not match fixture %+v", c, f)
	}
	if want := []bool{true, true, true, false}; !slices.Equal(c.Recurrent, want) {
		t.Fatalf("recurrent layers %v, want %v", c.Recurrent, want)
	}
	for l, layer := range m.Layers {
		if (layer.DeltaNet != nil) != c.Recurrent[l] || (layer.Attn != nil) == c.Recurrent[l] {
			t.Fatalf("layer %d has the wrong mixer", l)
		}
	}
}

func TestQuantQwen35FromGGUFRejects(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(meta map[string]any, tensors map[string]gguf.QuantTensor)
	}{
		{"architecture", func(meta map[string]any, _ map[string]gguf.QuantTensor) { meta["general.architecture"] = "qwen3" }},
		{"value heads not a multiple of key heads", func(meta map[string]any, _ map[string]gguf.QuantTensor) {
			meta["qwen35.ssm.group_count"] = uint32(3)
		}},
		{"inner size", func(meta map[string]any, _ map[string]gguf.QuantTensor) { meta["qwen35.ssm.inner_size"] = uint32(128) }},
		{"rope wider than head", func(meta map[string]any, _ map[string]gguf.QuantTensor) {
			meta["qwen35.rope.dimension_count"] = uint32(512)
		}},
		{"missing delta tensor", func(_ map[string]any, tensors map[string]gguf.QuantTensor) { delete(tensors, "blk.1.ssm_a") }},
		{"missing attention tensor", func(_ map[string]any, tensors map[string]gguf.QuantTensor) {
			delete(tensors, "blk.3.attn_q_norm.weight")
		}},
		{"query without gate rows", func(_ map[string]any, tensors map[string]gguf.QuantTensor) {
			tensors["blk.3.attn_q.weight"] = tensors["blk.3.attn_output.weight"]
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			raw := openQwen35Fixture(t)
			tc.mutate(raw.Metadata, raw.Tensors)
			if m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors); err == nil {
				m.Close()
				t.Fatal("loader accepted an invalid checkpoint")
			}
		})
	}
}

func TestQuantQwen35MoESkipsDraftBlock(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	checkQuantGGUFDispatch[*nlp.QuantQwen35](t, raw.RawFile)
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Config.Layers != 4 || len(m.Layers) != 4 || m.Layers[3].Attn == nil {
		t.Fatalf("unexpected trunk: %+v", m.Config)
	}
	for i, layer := range m.Layers {
		if layer.FFN != nil || layer.MoE == nil || layer.MoE.TopK != 8 || len(layer.MoE.Experts) != 16 || layer.MoE.SharedGate == nil {
			t.Fatalf("layer %d has invalid routed geometry", i)
		}
		if d := layer.DeltaNet; d != nil &&
			(d.BetaAlphaF32 == nil || !slices.Equal(d.BetaAlphaF32.Shape(), []int{m.Config.Dim, 2 * m.Config.ValueHeads})) {
			t.Fatalf("layer %d did not preserve the float32 gate projections", i)
		}
	}
	ctx := nlp.NewQuantProjectionContext(m.Out)
	logits, err := m.DecodeStep(ctx, m.NewDecodeState(), 17)
	if err != nil || len(logits) != m.Config.Vocab {
		t.Fatalf("CPU decode returned %d logits, %v", len(logits), err)
	}
}

type qwen35LogitSampler struct{ rows [][]float64 }

func (s *qwen35LogitSampler) Sample(logits []float64) int {
	s.rows = append(s.rows, logits)
	top := 0
	for i, v := range logits {
		if v > logits[top] {
			top = i
		}
	}
	return top
}

func (s *qwen35LogitSampler) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

// TestQuantQwen35GenerateMatchesDecode covers two full prefill tiles and a
// short tail, with both split and packed recurrence projections.
func TestQuantQwen35GenerateMatchesDecode(t *testing.T) {
	t.Run("split", func(t *testing.T) { checkQwen35Prefill(t, openQwen35Fixture(t)) })
	t.Run("packed", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen38GGUF(t, true))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		checkQwen35Prefill(t, raw)
	})
}

func checkQwen35Prefill(t *testing.T, raw *gguf.RawFileHandle) {
	t.Helper()
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int, 67)
	for i := range prompt {
		prompt[i] = (i*29 + 7) % m.Config.Vocab
	}
	sampler := &qwen35LogitSampler{}
	got, err := m.Generate(prompt, 6, sampler)
	if err != nil {
		t.Fatal(err)
	}
	ctx := nlp.NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	want := slices.Clone(prompt)
	var logits []float32
	for _, tok := range prompt {
		if logits, err = m.DecodeStep(ctx, st, tok); err != nil {
			t.Fatal(err)
		}
	}
	for len(want) < len(got) {
		row := sampler.rows[len(want)-len(prompt)]
		next := 0
		for i, v := range logits {
			if !(math.Abs(row[i]-float64(v)) <= 1e-5*max(1, math.Abs(float64(v)))) {
				t.Fatalf("pos %d logit %d: batched %g, sequential %g", len(want), i, row[i], v)
			}
			if v > logits[next] {
				next = i
			}
		}
		want = append(want, next)
		if logits, err = m.DecodeStep(ctx, st, next); err != nil {
			t.Fatal(err)
		}
	}
	if !slices.Equal(got, want) || len(got) != len(prompt)+6 {
		t.Fatalf("Generate = %v, step-by-step greedy = %v", got, want)
	}
	if st.Len() != len(got) {
		t.Fatalf("state consumed %d tokens, want %d", st.Len(), len(got))
	}
}
