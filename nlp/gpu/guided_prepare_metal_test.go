//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

// inlineGuide hides PrepareGuidedMask, so the scheduler builds each mask
// after the forward pass.
type inlineGuide struct {
	nlp.TokenSampler
	guide deviceGuidedSampler
	stop  nlp.StopTokener
}

func (g inlineGuide) GuidedBase() nlp.TokenSampler { return g.guide.GuidedBase() }
func (g inlineGuide) GuidedMask() []uint32         { return g.guide.GuidedMask() }
func (g inlineGuide) AcceptGuidedToken(id int)     { g.guide.AcceptGuidedToken(id) }
func (g inlineGuide) StopTokens() []int            { return g.stop.StopTokens() }

func newInlineGuide(s nlp.TokenSampler) nlp.TokenSampler {
	return inlineGuide{TokenSampler: s, guide: s.(deviceGuidedSampler), stop: s.(nlp.StopTokener)}
}

// Building masks during the forward pass keeps every guided token, also when
// other requests are cancelled at any point.
func TestPreparedMasksKeepGuidedTokens(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	vocab := make([]string, 128)
	for i := range vocab {
		vocab[i] = string(rune(i))
	}
	generate := func(streams int, wrap func(nlp.TokenSampler) nlp.TokenSampler) [][]int {
		dec, err := NewBatchedQuantMetalFromGGUF(raw, streams, 256)
		if err != nil {
			t.Fatal(err)
		}
		sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{})
		if err != nil {
			t.Fatal(err)
		}
		defer sch.Close()
		guide, err := nlp.NewJSONObjectGuide(vocab)
		if err != nil {
			t.Fatal(err)
		}
		out := make([][]int, streams)
		open := make([]*BatchStream, streams)
		stops := make([]context.CancelFunc, streams)
		for i := range open {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			stops[i] = cancel
			prompt := make([]int, 5+i)
			for j := range prompt {
				prompt[j] = 1 + (i*11+j*5)%120
			}
			base := nlp.NewSampler(uint64(i), nlp.WithTemperature(0.1), nlp.WithTopK(20))
			// Batches differ between runs, and with them the rounding of the
			// logits. Wide margins keep that from changing a draw.
			bias := make(map[int]float32)
			for id := range 127 {
				bias[id] = 1.5*float32((id*(7+2*i)+i)%127) - 95
			}
			for _, space := range " \t\r\n" {
				bias[int(space)] = -100 // or some requests draw nothing else
			}
			if i%2 == 1 {
				bias['"'], bias[','] = 100, 98 // short strings and many members
			}
			open[i], err = sch.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 40, LogitBias: bias, Sampler: wrap(guide.Sampler(base, 0))})
			if err != nil {
				t.Fatal(err)
			}
		}
		for i, stream := range open {
			for {
				id, err := stream.Next(t.Context())
				if err != nil {
					if !errors.Is(err, io.EOF) && !errors.Is(err, context.Canceled) {
						t.Fatal(err)
					}
					break
				}
				out[i] = append(out[i], id)
				if i%4 == 3 && len(out[i]) == 1+i/4 {
					stops[i]()
				}
			}
			if i%4 == 3 {
				out[i] = nil // where a cancelled stream ends is a race
			}
		}
		return out
	}
	distinct := map[int]bool{}
	for _, streams := range []int{1, 4, 16} {
		want := generate(streams, newInlineGuide)
		got := generate(streams, func(s nlp.TokenSampler) nlp.TokenSampler { return s })
		for i := range want {
			if !slices.Equal(got[i], want[i]) || i%4 != 3 && len(got[i]) == 0 {
				t.Fatalf("%d streams, request %d: prepared masks drew %v, want %v", streams, i, got[i], want[i])
			}
			for _, id := range want[i] {
				distinct[id] = true
			}
		}
	}
	if len(distinct) < 8 {
		t.Fatalf("the requests drew only %d distinct tokens", len(distinct))
	}
}
