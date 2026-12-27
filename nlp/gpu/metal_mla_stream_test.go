//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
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
		{2047, 2048, 65536 - 2047, 1024}, {2047, 2048, 65536 - 2046, 1024},
		{1023, 512, 1025, 512}, {2048, 2048, 31744, 1024}, {2048, 2048, 32767, 512}, {2048, 2048, 32768, 2048}, {2048, 2048, 65536, 512},
	} {
		if got := mlaPromptTile(tc.remaining, tc.budget, tc.pos, mlaLongMaxKeys); got != tc.want {
			t.Errorf("remaining %d, budget %d, position %d: tile %d, want %d", tc.remaining, tc.budget, tc.pos, got, tc.want)
		}
	}
	if got := mlaPromptTile(2048, 2048, 32768, mlaStreamMaxKeys); got != 512 {
		t.Fatalf("ordinary 32K horizon returned %d rows", got)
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

// Check the intermediate hidden rows as well as what the stem writes to KV.
// Compare the wide recording with a separate command for each narrow tile.
func TestDeepSeekLongStemMatchesNarrowPasses(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	const prefix, width = 65, 2048
	model, err := NewBatchedMetalFromGGUF(raw, 1, mlaStreamMaxKeys+width,
		WithMetalFastCachedAttentionRows(width), WithMetalKVPoolTokens(prefix+width+64))
	if err != nil {
		t.Fatal(err)
	}
	b := model.(*batchedMetalDecoder)
	defer b.Close()
	if !b.model.mlaLongPrefill {
		t.Skip("requires long compact MLA prefill")
	}
	ids := make([]int32, prefix+width)
	for i := range ids {
		ids[i] = int32(prompts[6144][i])
	}
	run := func(tile int) ([]float32, []byte) {
		t.Helper()
		d := b.model
		seq := b.NewSequence().(*metalBatchSequence)
		defer seq.Release()
		active := []gpudecode.BatchSequence{seq}
		if err := b.prefillBatchCache(active, [][]int32{ids[:prefix]}); err != nil {
			t.Fatal(err)
		}
		if err := b.reserveBatchKV(active, [][]int32{ids[prefix:]}); err != nil {
			t.Fatal(err)
		}
		record := func(tokens []int, states []uint32) []float32 {
			t.Helper()
			scratch, err := d.scratchForRows(tile)
			if err != nil {
				t.Fatal(err)
			}
			old := d.selectScratch(scratch)
			defer d.selectScratch(old)
			if err = b.uploadInputs(tokens, states); err != nil {
				t.Fatal(err)
			}
			r, err := d.ops.newRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			if tile == metalBatchTile {
				err = b.recordMLARange(r, states, false, nil, 0, mlaLongStemBlocks, mlaStreamMaxKeys)
			} else {
				err = b.recordLongMLAStem(r, states)
			}
			if err == nil {
				err = r.Finish()
			}
			if err != nil {
				t.Fatal(err)
			}
			part := make([]float32, tile*d.d)
			if err = d.dx.b.DownloadF32(part); err != nil {
				t.Fatal(err)
			}
			return part
		}
		var hidden []float32
		for start := 0; start < width; start += tile {
			tokens := make([]int, tile)
			states := make([]uint32, 2*tile)
			for i := range tokens {
				tokens[i] = int(ids[prefix+start+i])
				states[2*i] = b.cacheBase(seq)
				states[2*i+1] = uint32(prefix + start + i)
			}
			hidden = append(hidden, record(tokens, states)...)
		}
		var cache []byte
		for layer := range mlaLongStemBlocks {
			for j := prefix; j < prefix+width; {
				buf, off, end := b.latentRange(layer, int(b.cacheBase(seq)), j, prefix+width)
				part := make([]byte, 2*(end-j)*d.kvDim)
				if err := buf.(byteRangeBuffer).DownloadBytesRange(2*off, part); err != nil {
					t.Fatal(err)
				}
				cache = append(cache, part...)
				j = end
			}
		}
		return hidden, cache
	}
	want, kv := run(metalBatchTile)
	got, gotKV := run(width)
	if !slices.Equal(got, want) || !slices.Equal(gotKV, kv) {
		t.Fatal("wide stem changed hidden rows or compact cache bytes")
	}
}

// BenchmarkDeepSeekMetalPhysicalPrefill measures uncached requests through the first token.
func BenchmarkDeepSeekMetalPhysicalPrefill(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	prompt := slices.Repeat(prompts[6144], 11)
	for _, width := range []int{512, 1024, 2048} {
		b.Run(fmt.Sprintf("rows%d", width), func(b *testing.B) {
			for _, n := range []int{2047, 2048, 2049, 6144, 24576, 40960, 65536} {
				b.Run(fmt.Sprintf("prompt%d", n), func(b *testing.B) {
					capacity := max(25088, n+512)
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
					benchmarkDeepSeekFirstToken(b, scheduler, prompt[:96], 0)
					for b.Loop() {
						benchmarkDeepSeekFirstToken(b, scheduler, prompt[:n], 0)
					}
					b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
				})
			}
		})
	}
}

// BenchmarkDeepSeekMetalCachedSampling times divergent suffixes of one trained prefix.
func BenchmarkDeepSeekMetalCachedSampling(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	benchmarkDeepSeekCachedAppends(b, raw, prompts[6144], 32768, 2048, true, []int{1024, 2048})
}

// BenchmarkDeepSeekMetalShortCachedAppend measures first-token latency with
// a trained prefix. Each timed request has a different first suffix token.
func BenchmarkDeepSeekMetalShortCachedAppend(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	for _, prefix := range []int{8192, 40960, 65536} {
		b.Run(fmt.Sprintf("prefix%d", prefix), func(b *testing.B) {
			benchmarkDeepSeekCachedAppends(b, raw, prompts[6144], prefix, 512, false, []int{3, 5, 9, 10, 16, 18, 32})
		})
	}
}

func benchmarkDeepSeekCachedAppends(b *testing.B, raw *gguf.RawFileHandle, report []int, prefix, width int, fast bool, sizes []int) {
	capacity := prefix + width + metalKVPageTokens
	seed := slices.Repeat(report, prefix/len(report)+1)[:prefix+1]
	opts := []MetalBatchOption{WithMetalKVPoolTokens(capacity)}
	if fast {
		opts = append(opts, WithMetalFastCachedAttentionRows(width))
	}
	model, err := NewBatchedMetalFromGGUF(raw, 1, capacity, opts...)
	if err != nil {
		b.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{
		ReusePrompt: true, PrefillBatch: width, TokenBudget: width, Speculative: SpeculativeOff,
	})
	if err != nil {
		model.Close()
		b.Fatal(err)
	}
	defer scheduler.Close()
	benchmarkDeepSeekFirstToken(b, scheduler, seed, 0)
	vocab := model.(*batchedMetalDecoder).model.v
	branch := seed[prefix]
	for _, n := range sizes {
		b.Run(fmt.Sprintf("append%d", n), func(b *testing.B) {
			prompt := append(slices.Clone(seed[:prefix]), report[:n]...)
			for b.Loop() {
				// Force the prefix matcher to stop at the same row on every request.
				branch = (branch + 1) % vocab
				if branch == seed[prefix] {
					branch = (branch + 1) % vocab
				}
				prompt[prefix] = branch
				benchmarkDeepSeekFirstToken(b, scheduler, prompt, prefix)
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}

func benchmarkDeepSeekFirstToken(b *testing.B, scheduler *BatchScheduler, tokens []int, cached int) {
	b.Helper()
	stream, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: tokens, MaxNew: 1})
	if err != nil {
		b.Fatal(err)
	}
	if _, err = stream.Next(b.Context()); err != nil {
		b.Fatal(err)
	}
	if _, err = stream.Next(b.Context()); err != io.EOF || stream.CachedPromptTokens() != cached {
		b.Fatalf("completion error %v, reused %d tokens, want %d", err, stream.CachedPromptTokens(), cached)
	}
}
