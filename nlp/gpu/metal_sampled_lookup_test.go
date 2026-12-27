//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// Sampled, penalized and grammar-guided requests accept drafts and still
// produce the tokens of ordinary decoding, alone and in a batch. The logits
// of a window round differently from those of a single row, which can change
// a draw. The logits of the Llama fixture differ enough for that.
func TestMetalSampledLookupMatchesOrdinary(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		arch        string
		slots, pool int
	}{{"llama", 1, 0}, {"llama", 4, 768}, {"qwen35", 1, 0}, {"qwen35", 4, 768}} {
		t.Run(fmt.Sprintf("%s-%d-pool-%d", tc.arch, tc.slots, tc.pool), func(t *testing.T) {
			if tc.pool > 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				t.Skip("requires argument-buffer Metal KV")
			}
			vocab := 128
			var raw *gguf.RawFileHandle
			if tc.arch == "llama" {
				raw = mappedLlamaFixture(t)
			} else {
				vocab = testutil.Qwen35Fixture.Vocab
				var err error
				if raw, err = gguf.OpenRawModel(testutil.WriteQwen35GGUF(t)); err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { raw.Close() })
				raw.Metadata["qwen35.context_length"] = uint32(96)
			}
			dec, err := NewBatchedQuantMetalFromGGUF(raw, tc.slots, 96, WithMetalKVPoolTokens(tc.pool))
			if err != nil {
				t.Fatal(err)
			}
			sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{Speculative: SpeculativePromptLookup})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			t.Cleanup(sch.Close)
			prompt := make([]int, 30)
			for i := range prompt {
				prompt[i] = i % 10
			}
			run := func(requests []BatchRequest, disable bool) (out [][]int, stats []nlp.SpecStats) {
				t.Helper()
				streams := make([]*BatchStream, len(requests))
				for i, req := range requests {
					req.Prompt, req.MaxNew, req.DisableSpeculation = prompt, 24, disable
					if streams[i], err = sch.Submit(t.Context(), req); err != nil {
						t.Fatal(err)
					}
				}
				for _, stream := range streams {
					var tokens []int
					for {
						token, err := stream.Next(t.Context())
						if err == io.EOF {
							break
						}
						if err != nil {
							t.Fatal(err)
						}
						tokens = append(tokens, token)
					}
					out, stats = append(out, tokens), append(stats, stream.SpeculationStats())
				}
				return out, stats
			}
			proposed, accepted := 0, 0
			for _, kind := range sampledLookupRequests(t, vocab) {
				if tc.arch == "llama" && kind.draws {
					continue
				}
				for seed := range uint64(3) {
					requests := func() (out []BatchRequest) {
						for i := range tc.slots {
							out = append(out, kind.make(10*seed+uint64(i)))
						}
						return out
					}
					want, off := run(requests(), true)
					got, on := run(requests(), false)
					for i := range got {
						proposed, accepted = proposed+on[i].Proposed, accepted+on[i].Accepted
						if off[i].Proposed != 0 || !slices.Equal(got[i], want[i]) {
							t.Errorf("%s, seed %d, request %d: %v, want %v", kind.name, seed, i, got[i], want[i])
						}
					}
				}
			}
			if accepted == 0 || accepted == proposed {
				t.Errorf("%d of %d drafts accepted", accepted, proposed)
			}
		})
	}
}

// Drawing from one row of a window equals drawing from a buffer that holds
// only this row and sampling on the host, for every sampling path.
func TestMetalLogitsRowMatchesSingleRow(t *testing.T) {
	model, err := NewBatchedQuantMetalFromGGUF(mappedLlamaFixture(t), 1, 96)
	if err != nil {
		t.Skip(err)
	}
	defer model.Close()
	owner := model.(*batchedMetalDecoder)
	const width, rows = 1500, 5
	rng := rand.New(rand.NewPCG(3, 4))
	values := make([]float32, rows*width)
	for i := range values {
		values[i] = float32(rng.NormFloat64() * 3)
	}
	window, err := metal.NewDeviceBufferF32(values)
	if err != nil {
		t.Fatal(err)
	}
	defer window.Release()
	b := &batchIteration{}
	history := make([]int, 60)
	for i := range history {
		history[i] = i * 7 % width
	}
	for _, kind := range sampledLookupRequests(t, width) {
		drawn := map[int]bool{}
		for row := range rows {
			single, err := metal.NewDeviceBufferF32(values[row*width : (row+1)*width])
			if err != nil {
				t.Fatal(err)
			}
			for seed := range uint64(6) {
				pick := func(logits buffer) int {
					req := kind.make(seed)
					b.ready = []*scheduledBatchRequest{{history: history, sampler: req.Sampler, logitBias: req.LogitBias}}
					token, err := b.pickToken(0, nil, &metalBatchLogits{buf: logits, rows: 1, cols: width})
					if err != nil {
						t.Fatal(err)
					}
					return token
				}
				got, want := pick(&metalLogitsRow{buffer: window, owner: owner, row: row, cols: width}), pick(single)
				if got != want {
					t.Errorf("%s, row %d, seed %d: %d, want %d", kind.name, row, seed, got, want)
				}
				req := kind.make(seed)
				if host := sampleBatchRow(req.Sampler, values[row*width:(row+1)*width], make([]float64, width), history, req.LogitBias); got != host {
					t.Errorf("%s, row %d, seed %d: %d, host %d", kind.name, row, seed, got, host)
				}
				drawn[want] = true
			}
			single.Release()
		}
		if len(drawn) < 3 {
			t.Errorf("%s: only drew %v", kind.name, drawn)
		}
	}
}

type scorePicker struct {
	t      *testing.T
	greedy bool
	rows   int
}

func (p *scorePicker) picksWindow(int) bool { return !p.greedy }

func (p *scorePicker) pickToken(_ int, _ []int, logits gpudecode.BatchLogits) (int, error) {
	row := make([]float32, logits.Cols())
	if err := logits.DownloadF32(row); err != nil {
		return 0, err
	}
	best := 0
	for i, v := range row {
		if math.IsInf(float64(v), -1) {
			p.t.Fatalf("row %d lacks the score of token %d", p.rows, i)
		}
		if v > row[best] {
			best = i
		}
	}
	p.rows++
	return best, nil
}

// The head screen drops scores that cannot win, but a sampler reads them.
func TestMetalSampledLookupReadsCompleteScores(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 512, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, func(string) gguf.QuantType { return gguf.Q4_K })
	delete(raw.Tensors, "output.weight")
	randomQ6(t, raw, "token_embd.weight", 512, 256, 3, false)
	out, err := NewBatchedQuantMetalFromGGUF(raw, 1, 0, WithMetalHeadScreen())
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	b := out.(*batchedMetalDecoder)
	verify := func(pick *scorePicker, window []int) []int {
		seq := b.NewSequence()
		defer seq.Release()
		var active lookupPicker
		if pick != nil {
			active = pick
		}
		verified, err := b.verifySampledBatch([]gpudecode.BatchSequence{seq}, [][]int{window}, active)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(verified[0])
	}
	// The first two drafts are what the model predicts.
	window := []int{7}
	for range 2 {
		window = append(window, verify(nil, window)[len(window)-1])
	}
	window = append(window, (window[2]+1)%512)
	want := verify(nil, window)
	if screenedLogits(t, b.model) == 0 && b.model.headScreen == nil {
		t.Fatal("the head screen is off")
	}
	pick := &scorePicker{t: t}
	if got := verify(pick, window); !slices.Equal(got, want) || pick.rows != len(want) || len(want) < 3 {
		t.Fatalf("sampled %v in %d rows, greedy %v", got, pick.rows, want)
	}
}
