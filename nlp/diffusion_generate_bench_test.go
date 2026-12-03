package nlp_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/nlp"
)

func diffusionBenchModel(t testing.TB, vocab int) *nlp.DiffusionLM {
	t.Helper()
	m, err := nlp.NewDiffusionLM(nlp.DiffusionLMConfig{
		Vocab: vocab, Ctx: 32, Dim: 32, Heads: 4, Layers: 1,
	}, 7)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestExportDiffusionBenchFixture shares exact float64 weights and expected
// token IDs with the PyTorch comparison.
func TestExportDiffusionBenchFixture(t *testing.T) {
	dir := os.Getenv("GOAI_DIFFUSION_BENCH_DIR")
	if dir == "" {
		t.Skip("set GOAI_DIFFUSION_BENCH_DIR to export the PyTorch comparison fixture")
	}
	for _, vocab := range []int{4096, 32768} {
		m := diffusionBenchModel(t, vocab)
		base := filepath.Join(dir, fmt.Sprint(vocab))
		if err := npz.SaveFile(base+".npz", m.GPT.Safetensors()); err != nil {
			t.Fatal(err)
		}
		ids, err := m.DiffusionGenerate(32, 8, nlp.Greedy())
		if err != nil {
			t.Fatal(err)
		}
		data, err := json.Marshal(ids)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(base+".json", data, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkDiffusionGenerate(b *testing.B) {
	for _, vocab := range []int{4096, 32768} {
		b.Run(fmt.Sprint(vocab), func(b *testing.B) {
			model := diffusionBenchModel(b, vocab)
			sampler := nlp.Greedy()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := model.DiffusionGenerate(32, 8, sampler); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkDiffusionSchedule(b *testing.B) {
	for _, steps := range []int{8, 16, 32, 64} {
		for _, greedy := range []bool{false, true} {
			b.Run(fmt.Sprintf("length16-steps%d/greedy%t", steps, greedy), func(b *testing.B) {
				model := diffusionBenchModel(b, 4096)
				var sampler *nlp.Sampler
				if greedy {
					sampler = nlp.Greedy()
				} else {
					sampler = nlp.NewSampler(917)
				}
				b.ReportAllocs()
				for b.Loop() {
					if _, err := model.DiffusionGenerate(16, steps, sampler); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
