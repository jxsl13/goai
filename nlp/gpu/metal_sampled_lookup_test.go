//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
	"testing"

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
// only this row, for every sampling path.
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
				drawn[want] = true
			}
			single.Release()
		}
		if len(drawn) < 3 {
			t.Errorf("%s: only drew %v", kind.name, drawn)
		}
	}
}
