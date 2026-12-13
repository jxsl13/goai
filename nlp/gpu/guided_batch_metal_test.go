//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

type monitoredGuideDecoder struct {
	gpudecode.BatchedLlama
	downloads atomic.Int32
	masks     atomic.Int32
	scored    atomic.Int32
}

type monitoredGuideLogits struct {
	*metalBatchLogits
	dec *monitoredGuideDecoder
}

func (l monitoredGuideLogits) DownloadF32(dst []float32) error {
	l.dec.downloads.Add(1)
	return l.metalBatchLogits.DownloadF32(dst)
}

func (l monitoredGuideLogits) maskedArgmax(masks [][]uint32, out []int32) error {
	l.dec.masks.Add(1)
	return l.metalBatchLogits.maskedArgmax(masks, out)
}

func (l monitoredGuideLogits) maskedLogprobs(masks [][]uint32, counts []int32, capacity int, ids []int32, scores []float32) error {
	l.dec.scored.Add(1)
	return l.metalBatchLogits.maskedLogprobs(masks, counts, capacity, ids, scores)
}

func (d *monitoredGuideDecoder) Logits(seqs []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	out, err := d.BatchedLlama.Logits(seqs, tokens)
	if err != nil {
		return nil, err
	}
	return monitoredGuideLogits{out.(*metalBatchLogits), d}, nil
}

func TestMetalSchedulerGuidedGreedyStaysResident(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const slots, eos = 64, 77
	dec, err := NewBatchedMetalFromGGUF(mappedLlamaFixture(t), slots, 16)
	if err != nil {
		t.Fatal(err)
	}
	probe := &monitoredGuideDecoder{BatchedLlama: dec}
	sch, err := NewBatchScheduler(probe, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer sch.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	vocab := make([]string, 128)
	for i := range vocab {
		vocab[i] = "?"
	}
	vocab[12], vocab[19] = "a", "b"
	guide, err := nlp.NewRegexGuide("aba", vocab)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, slots)
	top := 3
	for i := 0; i < slots; i++ {
		req := BatchRequest{Prompt: []int{1}, MaxNew: 4, Options: []nlp.GenerateOption{nlp.WithEOS(eos)}}
		if i%2 == 0 {
			req.Sampler = guide.Sampler(nlp.Greedy(), eos)
		}
		if i%4 == 0 {
			req.Logprobs = &top
		}
		stream, err := sch.Submit(ctx, req)
		if err != nil {
			t.Fatal(err)
		}
		wg.Go(func() {
			var out []int
			for {
				token, err := stream.NextToken(ctx)
				if err == io.EOF {
					break
				}
				if err != nil {
					errs <- err
					return
				}
				if i%4 == 0 {
					if len(token.Logprobs) < 2 || token.Logprobs[0].ID != token.ID || math.Abs(float64(token.Logprobs[0].Logprob)) > 1e-6 {
						errs <- fmt.Errorf("guided row %d has invalid singleton scores %v", i, token.Logprobs)
						return
					}
				} else if len(token.Logprobs) != 0 {
					errs <- fmt.Errorf("unscored row %d received scores", i)
					return
				}
				out = append(out, token.ID)
			}
			if i%2 == 0 && !slices.Equal(out, []int{12, 19, 12, eos}) {
				errs <- fmt.Errorf("guided row %d produced %v", i, out)
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if n := probe.downloads.Load(); n != 0 {
		t.Fatalf("downloaded %d full logits batches", n)
	}
	if probe.scored.Load() == 0 {
		t.Fatal("no scored device draws ran")
	}
}
