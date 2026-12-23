package nlp_test

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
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

func TestQuantQwen35DecodeStepOwnsLogits(t *testing.T) {
	raw := openQwen35Fixture(t)
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ctx := nlp.NewQuantProjectionContext(m.Out)
	state := m.NewDecodeState()
	first, err := m.DecodeStep(ctx, state, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := slices.Clone(first)
	second, err := m.DecodeStep(ctx, state, 17)
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(first, second) {
		t.Fatal("the fixture produced equal logits for different input tokens")
	}
	if !slices.Equal(first, want) {
		t.Fatal("DecodeStep modified a previously returned logit slice")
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
		{"draft consumes every block", func(meta map[string]any, _ map[string]gguf.QuantTensor) {
			meta["qwen35.nextn_predict_layers"] = meta["qwen35.block_count"]
		}},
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

func TestQuantQwen35TrunkWithDraftBlock(t *testing.T) {
	raw := openQwen35Fixture(t)
	trunk, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer trunk.Close()
	blocks := trunk.Config.Layers
	if err := testutil.AppendQwen35Draft(raw.RawFile, blocks, trunk.Config.Dim); err != nil {
		t.Fatal(err)
	}

	withDraft, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer withDraft.Close()
	if withDraft.Config.Layers != blocks || len(withDraft.Layers) != blocks || !slices.Equal(withDraft.Config.Recurrent, trunk.Config.Recurrent) {
		t.Fatalf("draft changed the trunk geometry: %+v", withDraft.Config)
	}
	ctx := nlp.NewQuantProjectionContext(trunk.Out)
	wantState, gotState := trunk.NewDecodeState(), withDraft.NewDecodeState()
	for _, token := range []int{3, 17, 42} {
		want, err := trunk.DecodeStep(ctx, wantState, token)
		if err != nil {
			t.Fatal(err)
		}
		got, err := withDraft.DecodeStep(ctx, gotState, token)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("draft changed the trunk logits at token %d", token)
		}
	}
}

type qwen35ScriptedSampler struct {
	scriptSampler
	rows [][]float64
}

func (s *qwen35ScriptedSampler) SampleWithHistory(logits []float64, history []int) int {
	s.rows = append(s.rows, logits)
	return s.scriptSampler.SampleWithHistory(logits, history)
}

func TestQuantQwen35MTPVerification(t *testing.T) {
	t.Run("dense", func(t *testing.T) {
		checkQwen35MTPVerification(t, openQwen35Fixture(t), testutil.Qwen35Fixture.Dim)
	})
	t.Run("routed", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		checkQwen35MTPVerification(t, raw, 256)
	})
}

func checkQwen35MTPVerification(t *testing.T, raw *gguf.RawFileHandle, dim int) {
	t.Helper()
	f := testutil.Qwen35Fixture
	if err := testutil.AppendQwen35Draft(raw.RawFile, f.Layers, dim); err != nil {
		t.Fatal(err)
	}
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int, 67)
	for i := range prompt {
		prompt[i] = (i*29 + 7) % f.Vocab
	}
	// The draft always proposes 0. Exercise accept, reject, accept again,
	// then EOS from a verified guess. Capture every row seen by the sampler.
	tokens := []int{3, 0, 4, 17, 0, 8, 0, 29}
	for _, stop := range []int{0, 29} {
		opts := []nlp.GenerateOption{nlp.WithEOS(stop)}
		wantSampler := &qwen35ScriptedSampler{scriptSampler: scriptSampler{toks: tokens}}
		want, err := m.Generate(prompt, len(tokens), wantSampler, opts...)
		if err != nil {
			t.Fatal(err)
		}
		gotSampler := &qwen35ScriptedSampler{scriptSampler: scriptSampler{toks: tokens}}
		got, err := m.Generate(prompt, len(tokens), gotSampler, append(opts, nlp.WithMTP())...)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) || len(gotSampler.rows) != len(wantSampler.rows) {
			t.Fatalf("stop %d: generated %v across %d sampler calls, want %v across %d", stop,
				got[len(prompt):], len(gotSampler.rows), want[len(prompt):], len(wantSampler.rows))
		}
		for row, logits := range gotSampler.rows {
			if !slices.Equal(logits, wantSampler.rows[row]) {
				t.Fatalf("stop %d: target logits differ at generated row %d", stop, row)
			}
		}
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

// TestQuantQwen35GenerateMatchesDecode covers both a full final prefill
// tile and a short tail, with split and packed recurrence projections.
func TestQuantQwen35GenerateMatchesDecode(t *testing.T) {
	t.Run("split", func(t *testing.T) {
		raw := openQwen35Fixture(t)
		checkQwen35Prefill(t, raw, 64)
		checkQwen35Prefill(t, raw, 67)
	})
	t.Run("packed", func(t *testing.T) {
		raw, err := gguf.OpenRawModel(testutil.WriteQwen38GGUF(t, true))
		if err != nil {
			t.Fatal(err)
		}
		defer raw.Close()
		checkQwen35Prefill(t, raw, 64)
		checkQwen35Prefill(t, raw, 67)
	})
}

func checkQwen35Prefill(t *testing.T, raw *gguf.RawFileHandle, promptSize int) {
	t.Helper()
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int, promptSize)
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

func TestQuantQwen35PrefillWorkerParity(t *testing.T) {
	workers := runtime.GOMAXPROCS(0)
	if workers < 2 || parallel.Workers() < 2 {
		t.Skip("requires two CPU workers")
	}
	t.Cleanup(func() { runtime.GOMAXPROCS(workers) })
	raw := openQwen35Fixture(t)
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	prompt := make([]int, 97)
	for i := range prompt {
		prompt[i] = (i*13 + 19) % m.Config.Vocab
	}
	run := func(procs int) ([]int, [][]float64) {
		t.Helper()
		runtime.GOMAXPROCS(procs)
		sampler := &qwen35LogitSampler{}
		tokens, err := m.Generate(prompt, 4, sampler)
		if err != nil {
			t.Fatal(err)
		}
		return tokens, sampler.rows
	}
	want, serial := run(1)
	got, parallelRows := run(workers)
	if !slices.Equal(got, want) || len(parallelRows) != len(serial) {
		t.Fatal("parallel prefill changed generation")
	}
	for row, values := range serial {
		if !slices.EqualFunc(values, parallelRows[row], func(a, b float64) bool {
			return math.Float64bits(a) == math.Float64bits(b)
		}) {
			t.Fatalf("parallel prefill changed logits at generation step %d", row)
		}
	}
}
