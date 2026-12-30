package benchcompare

import (
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkCPUAdamWTraining times the full loss, gradients and optimizer
// update after the session's first step. Construction is outside the timer.
func BenchmarkCPUAdamWTraining(b *testing.B) {
	be, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, tc := range []struct {
		name                    string
		vocab, seq, dim, layers int
	}{
		{"GPT", 4096, 256, 512, 6},
		{"WideVocabulary", 32768, 128, 256, 2},
		{"Short", 4096, 128, 128, 2},
		{"Long", 4096, 512, 256, 2},
	} {
		b.Run(tc.name, func(b *testing.B) {
			cfg := nlp.GPTConfig{Vocab: tc.vocab, Ctx: tc.seq, Dim: tc.dim, Heads: tc.dim / 64, Layers: tc.layers, Eps: 1e-5}
			model := cpuAttentionRandomGPT(b, cfg, 4*cfg.Dim)
			if dir := os.Getenv("GOAI_BENCH_ADAMW_EXPORT"); dir != "" {
				if err := safetensors.SaveFile(filepath.Join(dir, tc.name+".safetensors"), model.Safetensors(), nil); err != nil {
					b.Fatal(err)
				}
			}
			tokens, targets := cpuAttentionGPTObjective(cfg)
			s, err := model.NewAdamWSession(backend.NewContext().WithBackend(be), tc.seq, nlp.DefaultGPTAdamWConfig(1e-3, 0.1))
			if err != nil {
				b.Fatal(err)
			}
			warm, err := s.Step(tokens, targets)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err = s.Step(tokens, targets); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(warm.AtF64(), "first-loss")
			b.ReportMetric(float64(tc.seq*b.N)/b.Elapsed().Seconds(), "tok/s")
			if err = s.Close(); err != nil {
				b.Fatal(err)
			}
		})
	}
}

// Compare an actual session against ordinary heap-backed gradient evaluation.
// These shapes exercise the combined QKV projection and the 512-token
// in-place residual path, which the small lifetime fixture does not reach.
func TestCPUAdamWWorkspaceProjectionParity(t *testing.T) {
	be, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU unavailable")
	}
	provider, ok := be.(interface {
		GPTAdamWWorkspaceBackend(tensor.Allocator) backend.Backend
	})
	if !ok || provider.GPTAdamWWorkspaceBackend(tensor.Heap()) == nil {
		t.Skip("workspace unavailable")
	}
	for _, seq := range []int{128, 512} {
		t.Run(strconv.Itoa(seq), func(t *testing.T) {
			cfg := nlp.GPTConfig{Vocab: 1024, Ctx: seq, Dim: 128, Heads: 2, Layers: 2, Eps: 1e-5}
			control := cpuAttentionRandomGPT(t, cfg, 4*cfg.Dim)
			candidate := cpuAttentionRandomGPT(t, cfg, 4*cfg.Dim)
			ctx := backend.NewContext().WithBackend(be)
			params := control.Params()
			config := nlp.DefaultGPTAdamWConfig(1e-3, 0.1)
			opt := nn.NewAdamWF32(params, config.LR, config.WeightDecay)
			opt.Beta1, opt.Beta2, opt.Eps = config.Beta1, config.Beta2, config.Eps
			session, err := candidate.NewAdamWSession(ctx, seq, config)
			if err != nil {
				t.Fatal(err)
			}
			defer session.Close()
			tokens, targets := cpuAttentionGPTObjective(cfg)
			for step := range 3 {
				for i := range tokens {
					tokens[i] = (i%31 + step*19) % cfg.Vocab
				}
				loss, grads, err := control.LossAndGrad(ctx, tokens, targets)
				if err != nil {
					t.Fatal(err)
				}
				byParam := make(map[*tensor.Tensor]*tensor.Tensor, len(params))
				for i, p := range params {
					byParam[p] = grads[i]
				}
				if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor { return byParam[p] }); err != nil {
					t.Fatal(err)
				}
				got, err := session.Step(tokens, targets)
				if err != nil {
					t.Fatal(err)
				}
				if math.Float32bits(got.Storage().F32()[0]) != math.Float32bits(loss.Storage().F32()[0]) {
					t.Fatalf("step %d loss differs", step)
				}
				for i, p := range candidate.Params() {
					if cpuAttentionTensorDigest(p) != cpuAttentionTensorDigest(params[i]) {
						t.Fatalf("step %d parameter %d differs", step, i)
					}
				}
			}
		})
	}
}
