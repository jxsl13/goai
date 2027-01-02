package nlp_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

type quantStepModel interface {
	Generate([]int, int, nlp.TokenSampler, ...nlp.GenerateOption) ([]int, error)
	Close() error
}

type quantStepFixture struct {
	model quantStepModel
	err   error
	step  func(int, int) (*tensor.Tensor, error)
}

func cachedFixture[S any](q interface {
	quantStepModel
	NewCache() *S
	DecodeStep(*backend.Context, *S, int, int) (*tensor.Tensor, error)
}, err error) quantStepFixture {
	if err != nil {
		return quantStepFixture{err: err}
	}
	c, ctx := q.NewCache(), backend.NewContext()
	return quantStepFixture{model: q, step: func(token, pos int) (*tensor.Tensor, error) { return q.DecodeStep(ctx, c, token, pos) }}
}

func recurrentFixture[S any](q interface {
	quantStepModel
	NewDecodeState() *S
	DecodeStep(*backend.Context, *S, int) (*tensor.Tensor, error)
}, err error) quantStepFixture {
	if err != nil {
		return quantStepFixture{err: err}
	}
	st, ctx := q.NewDecodeState(), backend.NewContext()
	return quantStepFixture{model: q, step: func(token, _ int) (*tensor.Tensor, error) { return q.DecodeStep(ctx, st, token) }}
}

func quantStepFixtures() []quantStepFixture {
	return []quantStepFixture{
		cachedFixture(nlp.QuantizeCohere(newQuantTestCohere(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeDeepSeekV2(newQuantTestDeepSeekV2(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeFalcon(newQuantTestFalcon(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeGemma(newQuantTestGemma(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeGemma2(newQuantTestGemma2(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeGPTNeoX(newQuantTestGPTNeoX(), gguf.Q8_0)),
		recurrentFixture(nlp.QuantizeJamba(newQuantTestJamba(), gguf.Q8_0)),
		recurrentFixture(nlp.QuantizeMamba(newQuantTestMamba(), gguf.Q8_0)),
		recurrentFixture(nlp.QuantizeMamba2(newQuantTestMamba2(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeMixtral(newQuantTestMixtral(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeMPT(newQuantTestMPT(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeOLMo2(newQuantTestOLMo2(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeStableLM(newQuantTestStableLM(), gguf.Q8_0)),
		cachedFixture(nlp.QuantizeStarCoder2(newQuantTestStarCoder2(), gguf.Q8_0)),
	}
}

type stepSampler func([]float64, []int) int

func (s stepSampler) Sample(logits []float64) int                     { return s(logits, nil) }
func (s stepSampler) SampleWithHistory(logits []float64, h []int) int { return s(logits, h) }

func TestQuantGenerateStepScores(t *testing.T) {
	for _, f := range quantStepFixtures() {
		t.Run(fmt.Sprintf("%T", f.model), func(t *testing.T) {
			if f.err != nil {
				t.Fatal(f.err)
			}
			defer f.model.Close()
			prompt := []int{1, 3, 2, 5, 4}
			pos := 0
			calls := 0
			sample := stepSampler(func(scores []float64, history []int) int {
				calls++
				var want *tensor.Tensor
				for ; pos < len(history); pos++ {
					var err error
					want, err = f.step(history[pos], pos)
					if err != nil {
						t.Fatal(err)
					}
				}
				if want == nil || len(scores) != want.Shape()[1] {
					t.Fatal("missing score row")
				}
				for i, v := range scores {
					if math.Float64bits(v) != math.Float64bits(want.AtF64(0, i)) {
						t.Fatalf("position %d score %d differs", pos, i)
					}
				}
				return calls
			})
			got, err := f.model.Generate(prompt, 3, sample)
			if err != nil || !slices.Equal(got, []int{1, 3, 2, 5, 4, 1, 2, 3}) {
				t.Fatalf("Generate = %v, %v", got, err)
			}
		})
	}
}

func BenchmarkQuantGenerateStepPrefill(b *testing.B) {
	for _, f := range quantStepFixtures() {
		if f.err != nil {
			b.Fatal(f.err)
		}
		b.Run(fmt.Sprintf("%T", f.model), func(b *testing.B) {
			defer f.model.Close()
			prompt := []int{1, 3, 2, 5, 4}
			sampler := nlp.Greedy()
			b.ReportAllocs()
			for b.Loop() {
				if _, err := f.model.Generate(prompt, 1, sampler); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestQuantGenerateStepLimits(t *testing.T) {
	q, err := nlp.QuantizeGPTNeoX(newQuantTestGPTNeoX(), gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	invalid := stepSampler(func([]float64, []int) int { return q.Config.Vocab })
	if _, err := q.Generate([]int{1}, 1, invalid); err == nil {
		t.Fatal("accepted invalid last sample")
	}
	if _, err := q.Generate(nil, 1, nlp.Greedy()); err == nil {
		t.Fatal("accepted empty prompt")
	}
	if _, err := q.Generate([]int{-1, 1}, 1, nlp.Greedy()); err == nil {
		t.Fatal("accepted invalid prefix")
	}
	prompt := make([]int, q.Config.Ctx)
	out, err := q.Generate(prompt, 3, invalid)
	if err != nil || !slices.Equal(out, prompt) {
		t.Fatalf("full context = %v, %v", out, err)
	}
	if _, err := q.Generate(append(prompt, 1), 1, nlp.Greedy()); err == nil {
		t.Fatal("accepted overlong prompt")
	}
}

func TestQuantMambaPromptTiles(t *testing.T) {
	q, err := nlp.QuantizeMamba(newQuantTestMamba(), gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	ctx := backend.NewContext()
	for _, size := range []int{2, 3, 4, 5, 31, 32, 33, 63, 64, 65} {
		prompt := make([]int, size)
		for i := range prompt {
			prompt[i] = (7*i + 1) % q.Config.Vocab
		}
		st := q.NewDecodeState()
		pos := 0
		sampler := stepSampler(func(scores []float64, history []int) int {
			var want *tensor.Tensor
			for ; pos < len(history); pos++ {
				var err error
				want, err = q.DecodeStep(ctx, st, history[pos])
				if err != nil {
					t.Fatal(err)
				}
			}
			for j, v := range scores {
				if math.Float64bits(v) != math.Float64bits(want.AtF64(0, j)) {
					t.Fatalf("prefix %d position %d column %d differs", size, pos, j)
				}
			}
			return 1
		})
		if _, err := q.Generate(prompt, 3, sampler); err != nil {
			t.Fatal(err)
		}
	}
}

func TestQuantAttentionPromptTiles(t *testing.T) {
	for _, qt := range []gguf.QuantType{gguf.Q8_0, gguf.Q4_0} {
		for _, size := range []int{2, 7, 31, 32, 33, 65} {
			neo, falcon, star := newQuantTestGPTNeoX(), newQuantTestFalcon(), newQuantTestStarCoder2()
			neo.Config.Ctx, falcon.Config.Ctx, star.Config.Ctx = 80, 80, 80
			for _, f := range []quantStepFixture{
				cachedFixture(nlp.QuantizeGPTNeoX(neo, qt)),
				cachedFixture(nlp.QuantizeFalcon(falcon, qt)),
				cachedFixture(nlp.QuantizeStarCoder2(star, qt)),
			} {
				t.Run(fmt.Sprintf("%T/%v/%d", f.model, qt, size), func(t *testing.T) {
					if f.err != nil {
						t.Fatal(f.err)
					}
					defer f.model.Close()
					prompt := make([]int, size)
					for i := range prompt {
						prompt[i] = (7*i + 1) % 12
					}
					pos := 0
					sampler := stepSampler(func(scores []float64, history []int) int {
						var want *tensor.Tensor
						for ; pos < len(history); pos++ {
							var err error
							want, err = f.step(history[pos], pos)
							if err != nil {
								t.Fatal(err)
							}
						}
						for j, v := range scores {
							if math.Float64bits(v) != math.Float64bits(want.AtF64(0, j)) {
								t.Fatalf("position %d score %d differs", pos, j)
							}
						}
						return 1
					})
					if _, err := f.model.Generate(prompt, 3, sampler); err != nil {
						t.Fatal(err)
					}
					if pos != size+2 {
						t.Fatalf("advanced %d steps, want %d", pos, size+2)
					}
				})
			}
		}
	}
}
