//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// An unaligned fork shares whole KV pages and copies a partial tail. Compare
// its continuations to independently recomputed prefixes in the same slots.
func TestDeepSeekStreamedPrefillFork(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	const prefix = 8193
	ids := make([]int32, prefix)
	for i := range ids {
		ids[i] = int32(prompts[6144][i%6144])
	}
	for _, paged := range []bool{false, true} {
		t.Run(fmt.Sprintf("paged%t", paged), func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalFastCachedAttention()}
			if paged {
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
			seed := func(seq gpudecode.BatchSequence) {
				for start := 0; start < prefix; start += 512 {
					if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{ids[start:min(start+512, prefix)]}); err != nil {
						t.Fatal(err)
					}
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
