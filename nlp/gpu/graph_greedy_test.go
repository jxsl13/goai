package gpu

import (
	"errors"
	"fmt"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type greedyTestGraph struct {
	gpudecode.LlamaGraph
	gpudecode.GraphLogits
	prompt []int
	calls  []string
	next   []int
	fail   map[string]error
}

func (g *greedyTestGraph) Prefill(prompt []int) ([]float32, error) {
	g.prompt = slices.Clone(prompt)
	g.calls = append(g.calls, "prefill")
	// All valid logits are below -1e38. The first of the tied maxima must win.
	return []float32{-3e38, -2e38, -2e38, -3e38}, g.fail["prefill"]
}

func (g *greedyTestGraph) Capture() error {
	g.calls = append(g.calls, "capture")
	return g.fail["capture"]
}

func (g *greedyTestGraph) Launch(token, pos int) error {
	g.calls = append(g.calls, fmt.Sprintf("launch(%d,%d)", token, pos))
	return g.fail["launch"]
}

func (g *greedyTestGraph) DeviceLogits() gpudecode.GraphLogits { return g }

func (g *greedyTestGraph) Step(token, pos int) ([]float32, error) {
	g.calls = append(g.calls, fmt.Sprintf("step(%d,%d)", token, pos))
	return []float32{0, -1, -2, 4}, nil
}

func (g *greedyTestGraph) TopK(k int) ([]int32, []float32, error) {
	g.calls = append(g.calls, fmt.Sprintf("topk(%d)", k))
	return []int32{3, 0}, []float32{4, 0}, nil
}

func (g *greedyTestGraph) Argmax() int {
	g.calls = append(g.calls, "argmax")
	id := g.next[0]
	g.next = g.next[1:]
	return id
}

func TestGraphLlamaGenerateGreedy(t *testing.T) {
	prompt := []int{2, 0}
	for _, tc := range []struct {
		name           string
		maxNew, maxLen int
		want           []int
		calls          []string
	}{
		{"context limit", 8, 5, []int{2, 0, 1, 3, 0}, []string{"prefill", "capture", "launch(1,2)", "argmax", "launch(3,3)", "argmax"}},
		{"requested token limit", 2, 8, []int{2, 0, 1, 3}, []string{"prefill", "capture", "launch(1,2)", "argmax"}},
		{"one slot left", 8, 3, []int{2, 0, 1}, []string{"prefill"}},
		{"zero tokens", 0, 5, []int{2, 0}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Only the first new token comes from host logits. Subsequent choices come
			// from Argmax on the device result after the corresponding graph launch.
			g := &greedyTestGraph{next: []int{3, 0}}
			d := &GraphLlamaDecoder{engine: g, maxLen: tc.maxLen}
			got, err := d.GenerateGreedy(prompt, tc.maxNew)
			if err != nil || !slices.Equal(got, tc.want) {
				t.Fatalf("GenerateGreedy = %v, %v; want %v", got, err, tc.want)
			}
			if !slices.Equal(g.calls, tc.calls) {
				t.Fatalf("calls = %v, want %v", g.calls, tc.calls)
			}
			if tc.maxNew > 0 && !slices.Equal(g.prompt, prompt) {
				t.Fatalf("prefill prompt = %v, want %v", g.prompt, prompt)
			}
		})
	}
}

func TestGraphLlamaGenerateSamplingBounds(t *testing.T) {
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	for _, tc := range []struct {
		name                 string
		maxNew, maxLen, topK int
		want                 []int
		calls                []string
	}{
		{"zero tokens", 0, 8, 0, []int{2, 0}, nil},
		{"one slot left", 5, 3, 0, []int{2, 0, 1}, []string{"prefill"}},
		{"host sampler", 2, 8, 0, []int{2, 0, 1, 3}, []string{"prefill", "capture", "step(1,2)"}},
		{"device candidates", 2, 8, 1, []int{2, 0, 1, 3}, []string{"prefill", "capture", "launch(1,2)", "topk(2)"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := &greedyTestGraph{}
			d := &GraphLlamaDecoder{engine: g, vocab: 4, maxLen: tc.maxLen}
			sampler := nlp.Greedy()
			sampler.TopK = tc.topK
			got, err := d.Generate([]int{2, 0}, tc.maxNew, sampler)
			if err != nil || !slices.Equal(got, tc.want) || !slices.Equal(g.calls, tc.calls) {
				t.Fatalf("Generate = %v, %v, calls %v; want %v, nil, %v", got, err, g.calls, tc.want, tc.calls)
			}
		})
	}
}

func TestGraphLlamaGenerationStopsBeforeCapture(t *testing.T) {
	for _, greedy := range []bool{false, true} {
		g := &greedyTestGraph{}
		d := &GraphLlamaDecoder{engine: g, vocab: 4, maxLen: 8}
		var observed []int
		opts := []nlp.GenerateOption{nlp.WithEOS(1), nlp.WithTokenCallback(func(token int) bool {
			observed = append(observed, token)
			return false
		})}
		var got []int
		var err error
		if greedy {
			got, err = d.GenerateGreedy([]int{2, 0}, 6, opts...)
		} else {
			got, err = d.Generate([]int{2, 0}, 6, nlp.Greedy(), opts...)
		}
		if err != nil || !slices.Equal(got, []int{2, 0, 1}) || !slices.Equal(observed, []int{1}) ||
			!slices.Equal(g.calls, []string{"prefill"}) {
			t.Fatalf("greedy=%t: got %v, streamed %v, calls %v, error %v", greedy, got, observed, g.calls, err)
		}
	}
}

func TestGraphLlamaGenerateGreedyErrors(t *testing.T) {
	for _, prompt := range [][]int{nil, {0, 1, 2}, {0, 1, 2, 3}} {
		d := &GraphLlamaDecoder{maxLen: 3}
		if got, err := d.GenerateGreedy(prompt, 1); err == nil || got != nil {
			t.Errorf("prompt %v: got %v, %v; want nil and an error", prompt, got, err)
		}
	}
	wantErr := errors.New("graph failure")
	for _, tc := range []struct {
		stage string
		calls []string
	}{
		{"prefill", []string{"prefill"}},
		{"capture", []string{"prefill", "capture"}},
		{"launch", []string{"prefill", "capture", "launch(1,1)"}},
	} {
		t.Run(tc.stage, func(t *testing.T) {
			g := &greedyTestGraph{fail: map[string]error{tc.stage: wantErr}}
			d := &GraphLlamaDecoder{engine: g, maxLen: 4}
			got, err := d.GenerateGreedy([]int{0}, 3)
			if got != nil || !errors.Is(err, wantErr) || !slices.Equal(g.calls, tc.calls) {
				t.Fatalf("got %v, error %v, calls %v; want nil, %v, %v", got, err, g.calls, wantErr, tc.calls)
			}
		})
	}
}
