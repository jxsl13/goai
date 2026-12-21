//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func TestMLABatchTile(t *testing.T) {
	for rows, want := range map[int]int{-1: 512, 0: 512, 512: 512, 1023: 512, 1024: 1024, 1536: 1024, 2047: 1024, 2048: 2048, 4096: 2048} {
		if got := mlaBatchTile(rows); got != want {
			t.Errorf("%d rows: tile %d, want %d", rows, got, want)
		}
	}
	for _, tc := range []struct{ remaining, budget, pos, want int }{
		{1023, 1024, 1024, 512}, {1023, 1024, 1025, 1023}, {2047, 2048, 0, 512}, {2047, 2048, 1, 2047},
		{2047, 1024, 1024, 1024}, {2046, 2048, 1024, 1024}, {2048, 2048, 0, 2048},
		{2047, 2048, 32768 - 2047, 2047}, {2047, 2048, 32768 - 2046, 1024},
		{1023, 512, 1025, 512}, {2048, 2048, 32768, 512},
	} {
		if got := mlaPromptTile(tc.remaining, tc.budget, tc.pos); got != tc.want {
			t.Errorf("remaining %d, budget %d, position %d: tile %d, want %d", tc.remaining, tc.budget, tc.pos, got, tc.want)
		}
	}
}

// An unaligned fork shares whole KV pages and copies a partial tail. Compare
// its continuations to independently recomputed prefixes in the same slots.
func TestDeepSeekStreamedPrefillFork(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	const prefix = 8193
	ids := make([]int32, prefix)
	for i := range ids {
		ids[i] = int32(prompts[6144][i%6144])
	}
	for _, tc := range []struct {
		paged bool
		rows  int
	}{{false, 512}, {true, 512}, {false, 1024}, {true, 2048}} {
		t.Run(fmt.Sprintf("paged%t/rows%d", tc.paged, tc.rows), func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalFastCachedAttentionRows(tc.rows)}
			if tc.paged {
				opts = append(opts, WithMetalKVPoolTokens(2*(prefix+1024)))
			}
			model, err := NewBatchedMetalFromGGUF(raw, 2, prefix+1024, opts...)
			if err != nil {
				t.Fatal(err)
			}
			b := model.(*batchedMetalDecoder)
			defer b.Close()
			if !b.model.mlaStreamPrefill {
				t.Skip("requires streamed compact MLA")
			}
			if tc.rows > metalBatchTile {
				// Warm the cache, then hold back one sampling token from a full tile.
				seq := b.NewSequence()
				active := []gpudecode.BatchSequence{seq}
				var err error
				for off := 0; off < 1536 && err == nil; off += 512 {
					err = b.prefillBatchCache(active, [][]int32{ids[off : off+512]})
				}
				if err == nil {
					err = b.prefillBatchCache(active, [][]int32{ids[1536 : 1536+tc.rows-1]})
				}
				seq.Release()
				if err != nil {
					t.Fatal(err)
				}
				if got := b.model.fullScratch.rows; got != tc.rows-1 {
					t.Fatalf("physical tail used %d rows, want %d", got, tc.rows-1)
				}
			}
			seed := func(seq gpudecode.BatchSequence) {
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{ids}); err != nil {
					t.Fatal(err)
				}
				if got := b.model.fullScratch.rows; got != tc.rows {
					t.Fatalf("physical prefill used %d rows, want %d", got, tc.rows)
				}
			}
			run := func(fork bool) []float32 {
				source, target := b.NewSequence(), b.NewSequence()
				defer source.Release()
				defer target.Release()
				seed(source)
				if fork {
					f := []promptPrefixFork{{source: source, target: target, length: prefix}}
					if err := b.forkPromptPrefixes(f); err != nil {
						t.Fatal(err)
					}
					if target.Len() != prefix {
						t.Fatalf("restored %d rows, want %d", target.Len(), prefix)
					}
				} else {
					seed(target)
				}
				long := slices.Clone(ids[57 : 57+511])
				active := []gpudecode.BatchSequence{source, target}
				if err := b.prefillBatchCache(active, [][]int32{{17}, long}); err != nil {
					t.Fatal(err)
				}
				slices.Reverse(active)
				var result []float32
				for j := range 4 {
					logits, err := b.Logits(active, []int32{int32(21 + j), int32(31 + j)})
					if err != nil {
						t.Fatal(err)
					}
					row := make([]float32, logits.Rows()*logits.Cols())
					err = logits.DownloadF32(row)
					logits.Free()
					if err != nil {
						t.Fatal(err)
					}
					for _, v := range row {
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							t.Fatal("nonfinite continuation")
						}
					}
					result = append(result, row...)
				}
				return result
			}
			want := run(false)
			got := run(true)
			if !slices.Equal(want, got) {
				t.Fatal("fork and independent prefixes produced different continuation logits")
			}
		})
	}
}

// BenchmarkDeepSeekMetalPhysicalPrefill measures uncached requests through the first token.
func BenchmarkDeepSeekMetalPhysicalPrefill(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	prompt := slices.Repeat(prompts[6144], 4)
	for _, width := range []int{512, 1024, 2048} {
		b.Run(fmt.Sprintf("rows%d", width), func(b *testing.B) {
			for _, n := range []int{6144, 24576} {
				b.Run(fmt.Sprintf("prompt%d", n), func(b *testing.B) {
					const capacity = 25088
					model, err := NewBatchedMetalFromGGUF(raw, 1, capacity, WithMetalKVPoolTokens(capacity), WithMetalFastCachedAttentionRows(width))
					if err != nil {
						b.Fatal(err)
					}
					scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{PrefillBatch: width, TokenBudget: width, Speculative: SpeculativeOff})
					if err != nil {
						model.Close()
						b.Fatal(err)
					}
					defer scheduler.Close()
					request := func(tokens []int) {
						b.Helper()
						stream, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: tokens, MaxNew: 1})
						if err != nil {
							b.Fatal(err)
						}
						if _, err = stream.Next(b.Context()); err != nil {
							b.Fatal(err)
						}
						if _, err = stream.Next(b.Context()); err != io.EOF || stream.CachedPromptTokens() != 0 {
							b.Fatalf("completion error %v, reused %d tokens", err, stream.CachedPromptTokens())
						}
					}
					request(prompt[:96])
					for b.Loop() {
						request(prompt[:n])
					}
					b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
				})
			}
		})
	}
}
