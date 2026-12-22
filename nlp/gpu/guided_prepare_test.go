package gpu

import (
	"context"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

type preparingSampler struct {
	nlp.TokenSampler
	base     nlp.TokenSampler
	prepared int
}

func (s *preparingSampler) PrepareGuidedMask()           { s.prepared++ }
func (s *preparingSampler) GuidedBase() nlp.TokenSampler { return s.base }

type preparingDecoder struct {
	timingDecoder
	forward func()
}

func (d *preparingDecoder) Logits(seqs []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	d.forward()
	return d.timingDecoder.Logits(seqs, tokens)
}

// The mask starts before the forward pass, except for the lone greedy request
// that tests its best candidates instead.
func TestGuidedMaskStartsBeforeForward(t *testing.T) {
	stochastic := nlp.NewSampler(1, nlp.WithTemperature(1), nlp.WithTopK(1))
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	for _, tc := range []struct {
		name     string
		ctx      context.Context
		base     nlp.TokenSampler
		logprobs int
		bias     map[int]float32
		want     int
	}{
		{"sampled", t.Context(), stochastic, -1, nil, 1},
		{"greedy", t.Context(), nlp.Greedy(), -1, nil, 0},
		{"greedy hard bias", t.Context(), nlp.Greedy(), -1, map[int]float32{0: float32(math.Inf(-1))}, 0},
		{"greedy soft bias", t.Context(), nlp.Greedy(), -1, map[int]float32{0: -1}, 1},
		{"greedy logprobs", t.Context(), nlp.Greedy(), 0, nil, 1},
		{"canceled", canceled, stochastic, -1, nil, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sampler := &preparingSampler{TokenSampler: tc.base, base: tc.base}
			r := &scheduledBatchRequest{
				ctx: tc.ctx, history: []int{1, 1, 1}, pos: 2, end: 6, sampler: sampler,
				logprobs: tc.logprobs, logitBias: tc.bias, stream: &BatchStream{tokens: make(chan BatchToken, 1)},
			}
			seen := -1
			dec := &preparingDecoder{timingDecoder{result: &timingLogits{}}, func() { seen = sampler.prepared }}
			b := batchIteration{ready: []*scheduledBatchRequest{r}, seqs: []gpudecode.BatchSequence{nil}, tokens: []int32{1}}
			b.prepareGuidedMasks(true)
			if sampler.prepared != tc.want {
				t.Fatalf("prepared %d masks, want %d", sampler.prepared, tc.want)
			}
			sampler.prepared = 0
			if tc.ctx.Err() == nil {
				if err := b.execute(dec, nil, true, SpeculativeOff); err != nil {
					t.Fatal(err)
				}
				if seen != tc.want {
					t.Fatalf("forward pass started after %d prepared masks, want %d", seen, tc.want)
				}
			}
			// One decode row stays alone while another prompt runs beside it.
			sampler.prepared = 0
			b.ready, b.prefill = []*scheduledBatchRequest{r}, []*scheduledBatchRequest{{ctx: t.Context()}}
			b.prepareGuidedMasks(false)
			if sampler.prepared != tc.want {
				t.Fatalf("single decode row prepared %d masks, want %d", sampler.prepared, tc.want)
			}
			// With another stream in the batch the draw needs every mask, and a
			// prompt's first mask can start while the prompt runs.
			sampler.prepared = 0
			b.ready, b.prefill = []*scheduledBatchRequest{r, {ctx: t.Context()}}, nil
			b.prepareGuidedMasks(false)
			b.ready, b.prefill = nil, []*scheduledBatchRequest{r}
			b.prepareGuidedMasks(false)
			want := 2
			if tc.ctx.Err() != nil {
				want = 0
			}
			if sampler.prepared != want {
				t.Fatalf("batched request prepared %d masks, want %d", sampler.prepared, want)
			}
		})
	}
}
