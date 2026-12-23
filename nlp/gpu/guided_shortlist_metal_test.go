//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

// Embedding the logits exposes the same device mask operations while forcing
// maskedDraw to take its full-vocabulary reference route.
type fullGuideLogits struct{ *metalBatchLogits }

type probeSampler interface {
	nlp.TokenSampler
	nlp.EOSReporter
	deviceGuidedSampler
	CanProbeGuidedToken(int) bool
	TryAcceptGuidedToken(int) bool
}

type observedGuide struct {
	probeSampler
	builds int
}

func (g *observedGuide) GuidedMask() []uint32 {
	g.builds++
	return g.probeSampler.GuidedMask()
}

func TestGreedyGrammarShortlistMatchesFullMask(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	t.Setenv("GOAI_DEVICE_TOPK_SAMPLE", "1")
	const width, eos = 64, 1
	vocab := make([]string, width)
	for i := range vocab {
		vocab[i] = "x"
	}
	vocab[3], vocab[4], vocab[61] = "a", "a", "b"
	for _, tc := range []struct {
		name, grammar string
		scores        map[int]float32
		background    float32
		bias          map[int]float32
		want, builds  int
	}{
		{"second_rank_and_tie", `root ::= "a" "b"`, map[int]float32{8: 10, 4: 8, 3: 8}, 0, nil, 3, 0},
		{"hard_bias", `root ::= "a" "b"`, map[int]float32{3: 11, 8: 10, 4: 8}, 0, map[int]float32{3: float32(math.Inf(-1))}, 4, 0},
		{"outside_shortlist", `root ::= "b"`, map[int]float32{61: 0}, 1, nil, 61, 1},
		{"eos_rejected", `root ::= "a"`, map[int]float32{eos: 11, 3: 5}, 0, nil, 3, 0},
		{"eos_accepted", `root ::= "a"?`, map[int]float32{eos: 11, 3: 5}, 0, nil, eos, 0},
		{"negative_infinity", `root ::= "a"`, nil, float32(math.Inf(-1)), nil, 3, 1},
		{"positive_infinity", `root ::= "a"`, map[int]float32{8: float32(math.Inf(1)), 4: float32(math.Inf(1))}, 0, nil, 4, 0},
		{"nan", `root ::= "a"`, map[int]float32{0: float32(math.NaN()), 4: 7}, 0, nil, 4, 0},
		{"all_nan", `root ::= "a"`, nil, float32(math.NaN()), nil, -1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			makeGuide := func() *observedGuide {
				gr, err := nlp.NewGrammarGuide(tc.grammar, vocab)
				if err != nil {
					t.Fatal(err)
				}
				s := gr.Sampler(nlp.Greedy(), eos)
				return &observedGuide{probeSampler: s.(probeSampler)}
			}
			values := make([]float32, width)
			for i := range values {
				values[i] = tc.background
			}
			for id, v := range tc.scores {
				values[id] = v
			}
			buf, err := (metal.Backend{}).NewDecodeBuffer(values)
			if err != nil {
				t.Fatal(err)
			}
			defer buf.Release()
			logits := &metalBatchLogits{buf: buf, rows: 1, cols: width}
			candidate, oracle := makeGuide(), makeGuide()
			step := func(s *observedGuide) *batchIteration {
				return &batchIteration{samplingRows: []batchSamplingRow{{enabled: true, sampler: s, bias: tc.bias, logprobs: -1}}}
			}
			got, used, err := step(candidate).maskedDraw(logits)
			if !used || err != nil {
				t.Fatalf("shortlist: used %v err %v", used, err)
			}
			want, used, err := step(oracle).maskedDraw(fullGuideLogits{logits})
			if !used || err != nil {
				t.Fatalf("reference: used %v err %v", used, err)
			}
			if !slices.Equal(got, want) || len(got) != 1 || int(got[0]) != tc.want || candidate.builds != tc.builds {
				t.Fatalf("got %v, full mask %v, expected %d; built %d full masks, expected %d", got, want, tc.want, candidate.builds, tc.builds)
			}
			if !slices.Equal(candidate.GuidedMask(), oracle.GuidedMask()) || candidate.EOSEmitted() != oracle.EOSEmitted() {
				t.Fatal("guide continuation diverged")
			}
		})
	}
}
