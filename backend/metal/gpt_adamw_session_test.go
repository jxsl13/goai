//go:build darwin && cgo

package metal_test

import (
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type gptAdamWSessionCapability interface {
	NewGPTAdamWSessionF32([]*tensor.Tensor, backend.GPTLossAndGradAttrs, backend.AdamWAttrs) (
		backend.AdamWSession, bool, error)
}

func TestGPTAdamWSessionMetalParitySyncAndLifetime(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.GPTConfig{Vocab: 16, Ctx: 6, Dim: 8, Heads: 2, Layers: 2, Eps: 1e-5}
	control := randGPTf32(t, cfg, 4*cfg.Dim)
	candidate := randGPTf32(t, cfg, 4*cfg.Dim)
	capability, ok := be.(gptAdamWSessionCapability)
	if !ok {
		t.Fatal("Metal backend lacks GPT AdamW session capability")
	}
	unsupported, supported, err := capability.NewGPTAdamWSessionF32(
		candidate.Params(), backend.GPTLossAndGradAttrs{}, backend.AdamWAttrs{})
	if err != nil || supported || unsupported != nil {
		t.Fatalf("invalid geometry: session=%v supported=%v err=%v", unsupported, supported, err)
	}
	tokens := []int{2, 5, 2, 9}
	targets := tensor.New(tensor.F32, tensor.Shape{len(tokens)})
	for i, token := range tokens {
		targets.SetF64(float64((token+1)%cfg.Vocab), i)
	}
	config := nlp.DefaultGPTAdamWConfig(1e-3, 0.1)
	session, err := candidate.NewAdamWSession(
		backend.NewContext().WithBackend(be), len(tokens), config)
	if err != nil {
		t.Fatal(err)
	}
	controlParams := control.Params()
	optimizer := nn.NewAdamWF32(controlParams, config.LR, config.WeightDecay)
	indices := make(map[*tensor.Tensor]int, len(controlParams))
	for i, parameter := range controlParams {
		indices[parameter] = i
	}
	ctx := backend.NewContext().WithBackend(be)
	initialCandidate := slices.Clone(candidate.Params()[0].Storage().F32())
	for step := 0; step < 3; step++ {
		wantLoss, grads, err := control.LossAndGrad(ctx, tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := optimizer.Step(func(parameter *tensor.Tensor) *tensor.Tensor {
			return grads[indices[parameter]]
		}); err != nil {
			t.Fatal(err)
		}
		gotLoss, err := session.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		closeMetalAdamWF32(t, "loss", gotLoss, wantLoss, 1e-4)
		if step == 0 && !slices.Equal(initialCandidate, candidate.Params()[0].Storage().F32()) {
			t.Fatal("resident Step mutated host parameters before Sync")
		}
		if err := session.Sync(); err != nil {
			t.Fatal(err)
		}
		for i, want := range control.Params() {
			closeMetalAdamWF32(t, "parameter", candidate.Params()[i], want, 8e-4)
		}
	}
	if err := session.Close(); err != nil {
		t.Fatal(err)
	}
	if err := session.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := session.Step(tokens, targets); err == nil {
		t.Fatal("Step succeeded after Close")
	}
}

// Interleave the ordinary objective and packed resident graph with the same
// geometry. Sync and Close must restore all attention matrices in host order.
func TestGPTAdamWSessionPackedProjections(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires the M2 Pro packed training path")
	}
	t.Run("standard FFN", func(t *testing.T) { checkPackedProjections(t, 2, 1024, 256) })
	t.Run("uneven FFN", func(t *testing.T) { checkPackedProjections(t, 6, 769, 256) })
	t.Run("short repeated tokens", func(t *testing.T) { checkPackedProjections(t, 6, 769, 63) })
}

func checkPackedProjections(t *testing.T, depth, hidden, seq int) {
	t.Helper()
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Fatal("Metal backend unavailable")
	}
	cfg := nlp.GPTConfig{Vocab: 8192, Ctx: seq + 1, Dim: 256, Heads: 4, Layers: depth, Eps: 1e-5}
	m := randGPTf32(t, cfg, hidden)
	ctx := backend.NewContext().WithBackend(be)
	options := nlp.DefaultGPTAdamWConfig(1e-4, 0.1)
	session, err := m.NewAdamWSession(ctx, seq, options)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	params := m.Params()
	var reference []*tensor.Tensor
	indices := make(map[*tensor.Tensor]int)
	addReference := func(w *tensor.Tensor) {
		copyW := tensor.FromFloat32(w.Shape(), w.Storage().F32())
		indices[copyW] = slices.Index(params, w)
		reference = append(reference, copyW)
	}
	for _, block := range m.Blocks {
		for _, w := range []*tensor.Tensor{block.Attn.Wq, block.Attn.Wk, block.Attn.Wv, block.Attn.Wo} {
			addReference(w)
		}
	}
	if seq < 256 {
		addReference(m.TokEmb)
		addReference(m.PosEmb)
	}
	optimizer := nn.NewAdamWF32(reference, options.LR, options.WeightDecay)
	tokens := make([]int, seq)
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	for step := range 2 {
		for i := range tokens {
			tokens[i] = step*seq + i
			if seq < 256 {
				tokens[i] = (i%5 + step*3) % cfg.Vocab
			}
			targets.Storage().F32()[i] = float32(tokens[i] + 1)
		}
		want, grads, err := m.LossAndGrad(ctx, tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := optimizer.Step(func(w *tensor.Tensor) *tensor.Tensor { return grads[indices[w]] }); err != nil {
			t.Fatal(err)
		}
		got, err := session.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if delta := math.Abs(got.AtF64() - want.AtF64()); !(delta <= 1e-5) {
			t.Fatalf("step %d loss differs by %g", step, delta)
		}
		if step == 0 {
			err = session.Sync()
		} else {
			err = session.Close()
		}
		if err != nil {
			t.Fatal(err)
		}
		for _, w := range reference {
			closeMetalAdamWF32(t, "session parameter", params[indices[w]], w, 2e-6)
		}
	}
}

func BenchmarkGPTAdamWSessionWideVocabulary(b *testing.B) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		b.Skip("Metal unavailable")
	}
	cfg := nlp.GPTConfig{Vocab: 32768, Ctx: 256, Dim: 256, Heads: 4, Layers: 2, Eps: 1e-5}
	model := randGPTf32(b, cfg, 4*cfg.Dim)
	tokens := make([]int, cfg.Ctx)
	targets := tensor.New(tensor.F32, tensor.Shape{cfg.Ctx})
	for i := range tokens {
		tokens[i] = i % 64
		targets.SetF64(float64((i+1)%64), i)
	}
	session, err := model.NewAdamWSession(backend.NewContext().WithBackend(be), len(tokens), nlp.DefaultGPTAdamWConfig(1e-3, 0.1))
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() {
		if err := session.Close(); err != nil {
			b.Error(err)
		}
	})
	if _, err := session.Step(tokens, targets); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if _, err := session.Step(tokens, targets); err != nil {
			b.Fatal(err)
		}
	}
}

// Repeated inputs share one gradient row. When a token leaves the next batch
// its zero gradient must still decay the weight and advance its AdamW moments.
func TestGPTAdamWSessionTokenRows(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	t.Run("long", func(t *testing.T) {
		cfg := nlp.GPTConfig{Vocab: 8192, Ctx: 256, Dim: 128, Heads: 2, Layers: 1, Eps: 1e-5}
		checkAdamWTokenRows(t, be, cfg, 256, 4*cfg.Dim, 0.1)
	})
	t.Run("identity decay", func(t *testing.T) {
		cfg := nlp.GPTConfig{Vocab: 8192, Ctx: 256, Dim: 128, Heads: 2, Layers: 1, Eps: 1e-5}
		checkAdamWTokenRows(t, be, cfg, 256, 4*cfg.Dim, 0)
	})
	t.Run("short unpacked attention", func(t *testing.T) {
		if metal.DeviceName() != "Apple M2 Pro" {
			t.Skip("requires the M2 Pro short compact gradient path")
		}
		cfg := nlp.GPTConfig{Vocab: 8192, Ctx: 64, Dim: 256, Heads: 4, Layers: 2, Eps: 1e-5}
		checkAdamWTokenRows(t, be, cfg, 63, 769, 0.1)
	})
}

func checkAdamWTokenRows(t *testing.T, be backend.Backend, cfg nlp.GPTConfig, seq, hidden int, weightDecay float64) {
	t.Helper()
	model := randGPTf32(t, cfg, hidden)
	ctx := backend.NewContext().WithBackend(be)
	config := nlp.DefaultGPTAdamWConfig(1e-3, weightDecay)
	session, err := model.NewAdamWSession(ctx, seq, config)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()

	want := tensor.New(tensor.F32, model.TokEmb.Shape())
	copy(want.Storage().F32(), model.TokEmb.Storage().F32())
	optimizer := nn.NewAdamWF32([]*tensor.Tensor{want}, config.LR, config.WeightDecay)
	tokens := make([]int, seq)
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	// This row is absent from every batch. Its moments stay zero but its
	// parameter must still receive one weight decay per step.
	unseenOffset := (cfg.Vocab / 2) * cfg.Dim
	unseen := append([]float32(nil), want.Storage().F32()[unseenOffset:unseenOffset+cfg.Dim]...)
	decay := 1 - float32(config.LR)*float32(config.WeightDecay)
	for step, ids := range [][]int{{0, 0, cfg.Vocab - 1}, {5}, {6, 9}, {cfg.Vocab - 1, 0}} {
		for i := range tokens {
			tokens[i] = ids[i%len(ids)]
			targets.Storage().F32()[i] = float32((tokens[i] + i + 1) % cfg.Vocab)
		}
		// Use the full embedding gradient produced by the public objective on
		// the current synchronized model as the reference for this update.
		wantLoss, grads, err := model.LossAndGrad(ctx, tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := optimizer.Step(func(*tensor.Tensor) *tensor.Tensor { return grads[0] }); err != nil {
			t.Fatal(err)
		}
		loss, err := session.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if delta := math.Abs(loss.AtF64() - wantLoss.AtF64()); !(delta <= 1e-5) {
			t.Fatalf("step %d loss differs by %g", step, delta)
		}
		if err := session.Sync(); err != nil {
			t.Fatal(err)
		}
		got, dense := model.TokEmb.Storage().F32(), want.Storage().F32()
		for i := range unseen {
			unseen[i] *= decay
			if math.Float32bits(got[unseenOffset+i]) != math.Float32bits(unseen[i]) {
				t.Fatalf("step %d unseen weight %d: got %g, want %g", step, i, got[unseenOffset+i], unseen[i])
			}
		}
		for i, value := range got {
			expected := dense[i]
			if delta := math.Abs(float64(value - expected)); !(delta <= 2e-6) {
				t.Fatalf("step %d token %d column %d: got %g, dense AdamW %g", step, i/cfg.Dim, i%cfg.Dim, value, expected)
			}
		}
	}
}

// Compare a session that keeps rows deferred across a correction-history wrap
// with one that materializes the complete embedding on short intervals.
func TestGPTAdamWSessionDeferredTokenHistory(t *testing.T) {
	if testing.Short() {
		t.Skip("covers an entire rotation of the Metal correction history")
	}
	if metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires the M2 Pro deferred embedding path")
	}
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	cfg := nlp.GPTConfig{Vocab: 8192, Ctx: 128, Dim: 256, Heads: 4, Layers: 1, Eps: 1e-5}
	const steps = 530
	ctx := backend.NewContext().WithBackend(be)
	config := nlp.DefaultGPTAdamWConfig(1e-3, 0.1)
	frequent := randGPTf32(t, cfg, 512)
	deferred := randGPTf32(t, cfg, 512)
	reference, err := frequent.NewAdamWSession(ctx, cfg.Ctx, config)
	if err != nil {
		t.Fatal(err)
	}
	defer reference.Close()
	candidate, err := deferred.NewAdamWSession(ctx, cfg.Ctx, config)
	if err != nil {
		t.Fatal(err)
	}
	defer candidate.Close()
	tokens := make([]int, cfg.Ctx)
	targets := tensor.New(tensor.F32, tensor.Shape{cfg.Ctx})
	for step := range steps {
		for i := range tokens {
			tokens[i] = 3 + i%5
			if step == 0 || step == steps-2 {
				tokens[i] = i % 2 * (cfg.Vocab - 1)
			}
			targets.Storage().F32()[i] = float32((tokens[i] + i + 1) % cfg.Vocab)
		}
		want, err := reference.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		got, err := candidate.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if want.AtF64() != got.AtF64() {
			t.Fatalf("step %d: loss %g, want %g", step, got.AtF64(), want.AtF64())
		}
		if step%16 == 0 {
			if err := reference.Sync(); err != nil {
				t.Fatal(err)
			}
		}
	}
	for i := range 2 {
		for _, session := range []*nlp.GPTAdamWSession{reference, candidate} {
			if err := session.Sync(); err != nil {
				t.Fatal(err)
			}
		}
		for j, want := range frequent.Params() {
			if got := deferred.Params()[j]; !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
				t.Fatalf("export %d: parameter %d differs after correction history wrap", i, j)
			}
		}
	}
}

func BenchmarkGPTAdamWSessionPaired(b *testing.B) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		b.Skip("Metal unavailable")
	}
	cfg := nlp.GPTConfig{Vocab: 4096, Ctx: 256, Dim: 512, Heads: 8, Layers: 6, Eps: 1e-5}
	control := randGPTf32(b, cfg, 4*cfg.Dim)
	candidate := randGPTf32(b, cfg, 4*cfg.Dim)
	tokens := make([]int, cfg.Ctx)
	targets := tensor.New(tensor.F32, tensor.Shape{cfg.Ctx})
	for i := range tokens {
		tokens[i] = i % cfg.Vocab
		targets.SetF64(float64(i%cfg.Vocab), i)
	}
	config := nlp.DefaultGPTAdamWConfig(1e-3, 0.1)
	session, err := candidate.NewAdamWSession(
		backend.NewContext().WithBackend(be), len(tokens), config)
	if err != nil {
		b.Fatal(err)
	}
	controlParams := control.Params()
	optimizer := nn.NewAdamWF32(controlParams, config.LR, config.WeightDecay)
	indices := make(map[*tensor.Tensor]int, len(controlParams))
	for i, parameter := range controlParams {
		indices[parameter] = i
	}
	ctx := backend.NewContext().WithBackend(be)
	controlStep := func() {
		_, grads, err := control.LossAndGrad(ctx, tokens, targets)
		if err != nil {
			b.Fatal(err)
		}
		if err := optimizer.Step(func(parameter *tensor.Tensor) *tensor.Tensor {
			return grads[indices[parameter]]
		}); err != nil {
			b.Fatal(err)
		}
	}
	candidateStep := func() {
		if _, err := session.Step(tokens, targets); err != nil {
			b.Fatal(err)
		}
	}
	controlStep()
	candidateStep()
	candidateFirst := os.Getenv("GOAI_GPT_ADAMW_CANDIDATE_FIRST") == "1"
	var controlDuration, candidateDuration time.Duration
	b.ResetTimer()
	for i := range b.N {
		candidateLeads := (i%2 == 0) == candidateFirst
		if candidateLeads {
			start := time.Now()
			candidateStep()
			candidateDuration += time.Since(start)
			start = time.Now()
			controlStep()
			controlDuration += time.Since(start)
			continue
		}
		start := time.Now()
		controlStep()
		controlDuration += time.Since(start)
		start = time.Now()
		candidateStep()
		candidateDuration += time.Since(start)
	}
	b.StopTimer()
	if err := session.Close(); err != nil {
		b.Fatal(err)
	}
	controlNS := float64(controlDuration.Nanoseconds()) / float64(b.N)
	candidateNS := float64(candidateDuration.Nanoseconds()) / float64(b.N)
	b.ReportMetric(controlNS, "control-ns/step")
	b.ReportMetric(candidateNS, "candidate-ns/step")
	b.ReportMetric(controlNS/candidateNS, "speedup")
	b.ReportMetric(float64(len(tokens))*1e9/candidateNS, "tok/s")
}

func closeMetalAdamWF32(t *testing.T, name string, got, want *tensor.Tensor, tolerance float64) {
	t.Helper()
	if got == nil || want == nil || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s shape mismatch: got %v want %v", name, got, want)
	}
	for i, value := range got.Storage().F32() {
		w := want.Storage().F32()[i]
		if delta := math.Abs(float64(value - w)); !(delta <= tolerance*(1+math.Abs(float64(w)))) {
			t.Fatalf("%s[%d]: got %g want %g delta %g tolerance %g", name, i, value, w, delta, tolerance)
		}
	}
}
