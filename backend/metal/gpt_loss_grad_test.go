//go:build darwin && cgo

package metal_test

import (
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type gptLossGradCapability interface {
	GPTLossAndGradF32([]*tensor.Tensor, backend.GPTLossAndGradAttrs) (*tensor.Tensor, []*tensor.Tensor, bool, error)
}

type countingGPTLossGradBackend struct {
	backend.Backend
	capability gptLossGradCapability
	calls      int
	used       bool
}

func (b *countingGPTLossGradBackend) GPTLossAndGradF32(
	in []*tensor.Tensor, attrs backend.GPTLossAndGradAttrs,
) (*tensor.Tensor, []*tensor.Tensor, bool, error) {
	b.calls++
	loss, grads, used, err := b.capability.GPTLossAndGradF32(in, attrs)
	b.used = used
	return loss, grads, used, err
}

func controlGPTLossAndGrad(
	t testing.TB, be backend.Backend, model *nlp.GPT, tokens []int, targets *tensor.Tensor,
) (*tensor.Tensor, []*tensor.Tensor) {
	t.Helper()
	tape := autograd.NewTapeOn(be)
	logits, err := model.Forward(tape.Context(), tokens)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := nn.CrossEntropy(tape.Context(), logits, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := tape.Backward(loss); err != nil {
		t.Fatal(err)
	}
	params := model.Params()
	grads := make([]*tensor.Tensor, len(params))
	for i, parameter := range params {
		grads[i] = tape.Grad(parameter)
		if grads[i] == nil {
			t.Fatalf("control parameter %d has no gradient", i)
		}
	}
	return loss, grads
}

func TestGPTLossAndGradMetalParityAndImmutability(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	capability, ok := be.(gptLossGradCapability)
	if !ok {
		t.Fatal("Metal backend lacks GPT loss-and-gradient capability")
	}
	cfg := nlp.GPTConfig{Vocab: 16, Ctx: 6, Dim: 8, Heads: 2, Layers: 2, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	tokens := []int{2, 5, 2, 9}
	targets := tensor.New(tensor.F32, tensor.Shape{len(tokens)})
	for i := range tokens {
		targets.SetF64(float64((tokens[i]+1)%cfg.Vocab), i)
	}
	allInputs := append([]*tensor.Tensor{targets}, model.Params()...)
	before := make([][]float32, len(allInputs))
	for i, value := range allInputs {
		before[i] = slices.Clone(value.Storage().F32())
	}
	wantLoss, wantGrads := controlGPTLossAndGrad(t, be, model, tokens, targets)
	counting := &countingGPTLossGradBackend{Backend: be, capability: capability}
	gotLoss, gotGrads, err := model.LossAndGrad(
		backend.NewContext().WithBackend(counting), tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	if counting.calls != 1 {
		t.Fatalf("whole-objective capability calls = %d, want 1", counting.calls)
	}
	closeGPTLossGradF32(t, "loss", gotLoss, wantLoss)
	if len(gotGrads) != len(wantGrads) {
		t.Fatalf("gradient count = %d, want %d", len(gotGrads), len(wantGrads))
	}
	for i := range gotGrads {
		closeGPTLossGradF32(t, "parameter gradient", gotGrads[i], wantGrads[i])
	}
	for i, value := range allInputs {
		if !slices.Equal(value.Storage().F32(), before[i]) {
			t.Fatalf("input or parameter %d mutated", i)
		}
	}
}

func TestGPTLossAndGradMetalIndexedEmbeddings(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	const seq = 256
	cfg := nlp.GPTConfig{Vocab: 8192, Ctx: seq + 1, Dim: 16, Heads: 2, Layers: 1, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	tokens := make([]int, seq)
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	ids := [...]int{0, cfg.Vocab - 1, 5}
	for i := range tokens {
		// Repeated rows need accumulation, and the final vocabulary row is valid.
		tokens[i] = ids[i%len(ids)]
		targets.SetF64(float64((tokens[i]+1)%cfg.Vocab), i)
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU reference backend unavailable")
	}
	wantLoss, wantGrads := controlGPTLossAndGrad(t, cpu, model, tokens, targets)
	capability, ok := be.(gptLossGradCapability)
	if !ok {
		t.Fatal("Metal backend lacks GPT loss-and-gradient capability")
	}
	counting := &countingGPTLossGradBackend{Backend: be, capability: capability}
	loss, grads, err := model.LossAndGrad(backend.NewContext().WithBackend(counting), tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	if counting.calls != 1 || !counting.used {
		t.Fatalf("Metal GPT objective calls=%d used=%t", counting.calls, counting.used)
	}
	closeGPTLossGradF32(t, "loss", loss, wantLoss)
	closeGPTLossGradF32(t, "token embeddings", grads[0], wantGrads[0])
	closeGPTLossGradF32(t, "position embeddings", grads[1], wantGrads[1])
	_, again, err := model.LossAndGrad(backend.NewContext().WithBackend(counting), tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	if counting.calls != 2 || !counting.used {
		t.Fatalf("repeated Metal GPT objective calls=%d used=%t", counting.calls, counting.used)
	}
	for i, name := range []string{"token", "position"} {
		if !slices.EqualFunc(grads[i].Storage().F32(), again[i].Storage().F32(), func(a, b float32) bool {
			return math.Float32bits(a) == math.Float32bits(b)
		}) {
			t.Fatalf("repeated Metal objective changed the %s embedding gradient", name)
		}
	}
	for i, g := range grads[0].Storage().F32() {
		if !slices.Contains(ids[:], i/cfg.Dim) && g != 0 {
			t.Fatalf("unused token gradient[%d] = %g", i, g)
		}
	}
	for i, g := range grads[1].Storage().F32()[seq*cfg.Dim:] {
		if g != 0 {
			t.Fatalf("unused position gradient[%d] = %g", i, g)
		}
	}
}

func TestGPTLossAndGradMetalSparseCrossEntropy(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	const seq, vocab = 256, 8192
	cfg := nlp.GPTConfig{Vocab: vocab, Ctx: seq, Dim: 16, Heads: 2, Layers: 1, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	// A unit first output feature makes each row of logits equal to head row zero.
	clear(model.LNf.Gamma.Storage().F32())
	clear(model.LNf.Beta.Storage().F32())
	model.LNf.Beta.Storage().F32()[0] = 1
	head := model.Head.Storage().F32()
	clear(head)
	const peak = 1e6
	for i := range vocab {
		head[i] = peak - 1200
	}
	head[0], head[1] = peak, peak-1
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	for i := 1; i < seq; i += 2 {
		targets.Storage().F32()[i] = vocab - 1
	}
	capability, ok := be.(gptLossGradCapability)
	if !ok {
		t.Fatal("Metal backend lacks GPT loss-and-gradient capability")
	}
	counter := &countingGPTLossGradBackend{Backend: be, capability: capability}
	loss, grads, err := model.LossAndGrad(backend.NewContext().WithBackend(counter), make([]int, seq), targets)
	if err != nil {
		t.Fatal(err)
	}
	if counter.calls != 1 || !counter.used {
		t.Fatalf("Metal GPT objective calls=%d used=%t", counter.calls, counter.used)
	}
	// Half the target probabilities underflow in FP32. The logit gap still contributes 600.
	wantLoss := 600 + math.Log1p(math.Exp(-1))
	if got := loss.AtF64(); !(math.Abs(got-wantLoss) <= 2e-4) {
		t.Fatalf("loss=%g want %g", got, wantLoss)
	}
	p0 := 1 / (1 + math.Exp(-1))
	for i, g := range grads[len(grads)-1].Storage().F32() {
		want := 0.
		switch i {
		case 0:
			want = p0 - 0.5
		case 1:
			want = 1 - p0
		case vocab - 1:
			want = -0.5
		}
		if !(math.Abs(float64(g)-want) <= 2e-6) {
			t.Fatalf("head gradient[%d]=%g want %g", i, g, want)
		}
	}
}

func TestGPTLossAndGradMetalCausalAttention(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU reference backend unavailable")
	}
	const seq = 512
	cfg := nlp.GPTConfig{Vocab: 31, Ctx: seq, Dim: 128, Heads: 2, Layers: 1, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	// Let values from the second half substantially affect the logits if the causal mask is lost.
	attn := model.Blocks[0].Attn
	for _, weight := range []*tensor.Tensor{attn.Wv, attn.Wo} {
		clear(weight.Storage().F32())
		for i := range cfg.Dim {
			weight.SetF64(1, i, i)
		}
	}
	tokens := make([]int, seq)
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	for i := range tokens {
		tokens[i] = i / (seq / 2)
		targets.SetF64(float64(1-tokens[i]), i)
	}
	wantLoss, wantGrads := controlGPTLossAndGrad(t, cpu, model, tokens, targets)
	capability, ok := be.(gptLossGradCapability)
	if !ok {
		t.Fatal("Metal backend lacks GPT loss-and-gradient capability")
	}
	counter := &countingGPTLossGradBackend{Backend: be, capability: capability}
	loss, grads, err := model.LossAndGrad(backend.NewContext().WithBackend(counter), tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	if counter.calls != 1 || !counter.used {
		t.Fatalf("Metal GPT objective calls=%d used=%t", counter.calls, counter.used)
	}
	closeGPTLossGradF32(t, "loss", loss, wantLoss)
	for i, grad := range grads {
		closeGPTLossGradF32(t, "causal attention parameter gradient", grad, wantGrads[i])
	}
}

func TestGPTLossAndGradMetalLargeTransfers(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	// The parameter and gradient buffers exceed the parallel copy threshold.
	cfg := nlp.GPTConfig{Vocab: 4096, Ctx: 32, Dim: 256, Heads: 4, Layers: 3, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	tokens := []int{1, 2, 1, 4, 5, 6, 7, 8}
	targets := tensor.FromFloat32(tensor.Shape{len(tokens)}, []float32{2, 1, 4, 5, 6, 7, 8, 9})
	ctx := backend.NewContext().WithBackend(be)

	wantLoss, wantGrads := controlGPTLossAndGrad(t, be, model, tokens, targets)
	loss, grads, err := model.LossAndGrad(ctx, tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	closeGPTLossGradF32(t, "loss", loss, wantLoss)
	for i, grad := range grads {
		closeGPTLossGradF32(t, "gradient after parallel readback", grad, wantGrads[i])
	}

	firstHeadGrad := slices.Clone(grads[len(grads)-1].Storage().F32())
	targets.SetF64(25, 0)
	_, secondGrads, err := model.LossAndGrad(ctx, tokens, targets)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(firstHeadGrad, grads[len(grads)-1].Storage().F32()) {
		t.Fatal("a later objective changed an earlier gradient")
	}
	if slices.Equal(firstHeadGrad, secondGrads[len(secondGrads)-1].Storage().F32()) {
		t.Fatal("a changed target did not change the head gradient")
	}
}

func benchmarkGPTObjectiveModel(t testing.TB) (*nlp.GPT, []int, *tensor.Tensor) {
	t.Helper()
	cfg := nlp.GPTConfig{Vocab: 4096, Ctx: 256, Dim: 512, Heads: 8, Layers: 6, Eps: 1e-5}
	model := randGPTf32(t, cfg, 4*cfg.Dim)
	tokens := make([]int, cfg.Ctx)
	targets := tensor.New(tensor.F32, tensor.Shape{cfg.Ctx})
	for i := range tokens {
		tokens[i] = i % cfg.Vocab
		targets.SetF64(float64((i+1)%cfg.Vocab), i)
	}
	return model, tokens, targets
}

func BenchmarkGPTLossAndGradObjective(b *testing.B) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		b.Skip("Metal unavailable")
	}
	model, tokens, targets := benchmarkGPTObjectiveModel(b)
	ctx := backend.NewContext().WithBackend(be)
	if _, _, err := model.LossAndGrad(ctx, tokens, targets); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for range b.N {
		if _, _, err := model.LossAndGrad(ctx, tokens, targets); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(len(tokens))*float64(b.N)/b.Elapsed().Seconds(), "tok/s")
}

func BenchmarkGPTLossAndGradObjectivePaired(b *testing.B) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		b.Skip("Metal unavailable")
	}
	model, tokens, targets := benchmarkGPTObjectiveModel(b)
	candidateCtx := backend.NewContext().WithBackend(be)
	controlGPTLossAndGrad(b, be, model, tokens, targets)
	if _, _, err := model.LossAndGrad(candidateCtx, tokens, targets); err != nil {
		b.Fatal(err)
	}
	candidateFirst := os.Getenv("GOAI_GPT_LOSS_GRAD_CANDIDATE_FIRST") == "1"
	var controlDuration, candidateDuration time.Duration
	b.ResetTimer()
	for i := range b.N {
		candidateLeads := (i%2 == 0) == candidateFirst
		if candidateLeads {
			start := time.Now()
			if _, _, err := model.LossAndGrad(candidateCtx, tokens, targets); err != nil {
				b.Fatal(err)
			}
			candidateDuration += time.Since(start)
			start = time.Now()
			controlGPTLossAndGrad(b, be, model, tokens, targets)
			controlDuration += time.Since(start)
			continue
		}
		start := time.Now()
		controlGPTLossAndGrad(b, be, model, tokens, targets)
		controlDuration += time.Since(start)
		start = time.Now()
		if _, _, err := model.LossAndGrad(candidateCtx, tokens, targets); err != nil {
			b.Fatal(err)
		}
		candidateDuration += time.Since(start)
	}
	b.StopTimer()
	controlNS := float64(controlDuration.Nanoseconds()) / float64(b.N)
	candidateNS := float64(candidateDuration.Nanoseconds()) / float64(b.N)
	b.ReportMetric(controlNS, "control-ns/objective")
	b.ReportMetric(candidateNS, "candidate-ns/objective")
	b.ReportMetric(controlNS/candidateNS, "speedup")
}

func closeGPTLossGradF32(t *testing.T, name string, got, want *tensor.Tensor) {
	t.Helper()
	if got == nil || want == nil || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s shape mismatch: got %v want %v", name, got, want)
	}
	for i, value := range got.Storage().F32() {
		w := want.Storage().F32()[i]
		tolerance := float32(5e-4 + 8e-4*math.Abs(float64(w)))
		if delta := float32(math.Abs(float64(value - w))); !(delta <= tolerance) {
			t.Fatalf("%s[%d]: candidate=%g control=%g delta=%g tolerance=%g", name, i, value, w, delta, tolerance)
		}
	}
}
