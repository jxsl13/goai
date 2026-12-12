package gpu

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestRecurrentDecoderRejectsOutOfOrderSteps(t *testing.T) {
	for _, tt := range []struct {
		name string
		d    *Decoder
	}{
		{"Mamba", &Decoder{mamba: true}},
		{"Mamba-2", &Decoder{mamba2: true}},
		{"Jamba", &Decoder{jamba: true}},
		{"RWKV", &Decoder{rwkv: true}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.d.maxLen, tt.d.v, tt.d.recurrentPos = 32, 64, 8
			for _, pos := range []int{7, 9} {
				if _, err := tt.d.Step(3, pos); err == nil || !strings.Contains(err.Error(), "needs position 8") {
					t.Fatalf("Step at position %d: %v", pos, err)
				}
			}
			if _, err := tt.d.StepN([]int{3, 5}, 7); err == nil || !strings.Contains(err.Error(), "needs position 8") {
				t.Fatalf("StepN at position 7: %v", err)
			}
			if _, err := newSpeculativeRollback(tt.d); err == nil {
				t.Fatal("speculation accepted a recurrent decoder without checkpoint support")
			}
		})
	}
}

type speculativeWindowRecorder struct {
	windows []int
	steps   int
}

func (*speculativeWindowRecorder) Vocab() int { return 2 }
func (*speculativeWindowRecorder) Ctx() int   { return 128 }

func (d *speculativeWindowRecorder) Step(_, _ int) ([]float32, error) {
	d.steps++
	return []float32{0, 1}, nil
}

func (d *speculativeWindowRecorder) StepN(tokens []int, _ int) ([]float32, error) {
	d.windows = append(d.windows, len(tokens))
	rows := make([]float32, len(tokens)*d.Vocab())
	for i := range tokens {
		rows[i*d.Vocab()+1] = 1
	}
	return rows, nil
}

func (*speculativeWindowRecorder) StepNLast([]int, int) ([]float32, error) {
	return []float32{0, 1}, nil
}

func TestGreedySpeculationRespectsTokenBudget(t *testing.T) {
	prompt := []int{1, 1, 1, 1, 1, 1, 1, 1}
	for _, tt := range []struct {
		name string
		run  func(target, draft Stepper, budget int) ([]int, nlp.SpecStats, error)
	}{
		{"draft model", func(target, draft Stepper, budget int) ([]int, nlp.SpecStats, error) {
			return SpeculativeGenerate(target, draft, prompt, budget, 4, nlp.Greedy(), 1)
		}},
		{"prompt lookup", func(target, _ Stepper, budget int) ([]int, nlp.SpecStats, error) {
			return PromptLookupGenerate(target, prompt, budget, 1, 3, nlp.Greedy(), 1)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for _, windows := range [][]int{{1}, {3}, {4, 1}, {4, 2}} {
				budget := 0
				for _, size := range windows {
					budget += size
				}
				target, draft := new(speculativeWindowRecorder), new(speculativeWindowRecorder)
				out, stats, err := tt.run(target, draft, budget)
				if err != nil {
					t.Fatal(err)
				}
				want := append(slices.Clone(prompt), slices.Repeat([]int{1}, budget)...)
				if !slices.Equal(out, want) || !slices.Equal(target.windows, windows) {
					t.Fatalf("budget %d: tokens %v, windows %v; want tokens %v, windows %v",
						budget, out, target.windows, want, windows)
				}
				proposals := budget - len(windows)
				if stats.Proposed != proposals || stats.Accepted != proposals {
					t.Fatalf("budget %d: got %+v, want %d proposed and accepted", budget, stats, proposals)
				}
				if tt.name == "draft model" && draft.steps != budget-1 {
					t.Fatalf("budget %d: got %d draft steps, want %d", budget, draft.steps, budget-1)
				}
			}
		})
	}
}

func TestPromptLookupStreamsOnlyEmittedTokens(t *testing.T) {
	prompt := []int{1, 1, 1, 1, 1, 1, 1, 1}
	target := new(speculativeWindowRecorder)
	var seen []int
	got, stats, err := PromptLookupGenerate(target, prompt, 8, 1, 4, nlp.Greedy(), 1,
		nlp.WithTokenCallback(func(token int) bool {
			seen = append(seen, token)
			return len(seen) == 2
		}))
	if err != nil || len(got) != len(prompt)+2 || !slices.Equal(got[len(prompt):], []int{1, 1}) || !slices.Equal(seen, []int{1, 1}) ||
		len(target.windows) != 1 || stats.Proposed < 2 || stats.Accepted != 2 {
		t.Fatalf("generated %v, streamed %v, stats %+v, windows %v, error %v", got, seen, stats, target.windows, err)
	}
}

func TestVerifyWindowMatchesDistributions(t *testing.T) {
	// Ties select the earliest index. A leading NaN keeps index zero in greedy mode.
	logits := []float32{0, 3, 3, 5, 0, 1, 0, 1, 5}
	for _, temp := range []float64{0, -1, 0.8} {
		sampler := &nlp.Sampler{Temperature: temp}
		rows := slices.Clone(logits)
		if temp <= 0 {
			rows[3] = float32(math.NaN())
		}
		for _, guesses := range [][]int{nil, {1, 0}, {1, 2}, {2, 0}} {
			var ps, qs [][]float64
			for i := 0; i <= len(guesses); i++ {
				row := rows[i*3 : i*3+3]
				ps = append(ps, sampler.Dist([]float64{float64(row[0]), float64(row[1]), float64(row[2])}))
				if i < len(guesses) {
					q := make([]float64, 3)
					q[guesses[i]] = 1
					qs = append(qs, q)
				}
			}
			for seed := range uint64(12) {
				want := nlp.SpeculativeRun(ps, qs, guesses, rand.New(rand.NewPCG(seed, 7)))
				got := verifyWindow(sampler, rows, 3, qs, guesses, rand.New(rand.NewPCG(seed, 7)))
				if !slices.Equal(got, want) {
					t.Fatalf("temperature %g, guesses %v, seed %d: got %v, want %v", temp, guesses, seed, got, want)
				}
			}
		}
	}
}
