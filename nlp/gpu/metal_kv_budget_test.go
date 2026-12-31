//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestMetalKVReadBudget isolates the benefit of reading fewer resident
// pages. Time one token after full prefill, then replay the entire
// question with each budget to test retrieval. Selection is free,
// and the oracle knows which page contains the requested fact.
func TestMetalKVReadBudget(t *testing.T) {
	path := os.Getenv("GOAI_TEST_KV_BUDGET_QWEN3")
	if testing.Short() || path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_KV_BUDGET_QWEN3")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	for i := range 4000 {
		fmt.Fprintf(&text, "Record %d. The color of parcel %d is %s.\n", i, i, []string{"red", "green", "blue", "orange"}[i%4])
	}
	filler := tok.Encode(text.String())
	fact := tok.Encode("\nThe secret color of the lighthouse is purple. Remember it.\n")
	question := tok.Encode("\nWhat is the secret color of the lighthouse? The secret color of the lighthouse is")
	const outputs = 6
	if len(question)+outputs > metalKVPageTokens || len(fact) > metalKVPageTokens || len(filler) < 32768 {
		t.Fatal("unexpected Qwen3 tokenization")
	}
	for _, n := range []int{4096, 16384, 32768} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			b := openDenseReplayBatch(t, path, 1, n)
			if b.paged == nil || b.paged.layout.q8 || !b.canTruncate() {
				t.Fatal("requires dense paged F16 KV")
			}
			for _, layer := range b.model.blocks {
				if layer.attentionWindow != 0 {
					t.Fatal("requires full attention")
				}
			}
			seq := b.NewSequence()
			defer seq.Release()
			ids := make([]int32, n)
			for i, v := range filler[:n] {
				ids[i] = int32(v)
			}
			for i, v := range fact {
				ids[n/4+i] = int32(v)
			}
			for i, v := range question {
				ids[n-len(question)+i] = int32(v)
			}
			prefillStart := time.Now()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{ids[:n-1]}); err != nil {
				t.Fatal(err)
			}
			t.Logf("full prefill %v, logical F16 KV %d MiB", time.Since(prefillStart), int64(n/metalKVPageTokens)*b.paged.layout.pageBytes>>20)
			// The final page stays writable at its original logical position.
			// Only the read-only pages at the start of the window are remapped.
			p := b.paged
			table := slices.Clone(p.tableHost)
			const budget = 1024
			start := (n - budget) / metalKVPageTokens
			type probe struct {
				name   string
				window int
				pages  []float32
			}
			factPage := n / 4 / metalKVPageTokens
			cases := []probe{
				{"full", 0, nil},
				{"recent", budget, nil},
				{"sink", budget, table[:1]},
				{"oracle", budget, append([]float32{table[0]}, table[factPage:factPage+8]...)},
			}
			selectPages := func(c probe) {
				copy(p.tableHost, table)
				copy(p.tableHost[start:], c.pages)
				p.dirty = true
				for l := range b.model.blocks {
					b.model.blocks[l].attentionWindow = c.window
				}
			}
			times := make([][]time.Duration, len(cases))
			var ref []float32
			// Warm once and rotate each policy through every position
			// three times. Include table upload and full logit readback.
			for pass := range 13 {
				for j := range cases {
					i := (j + pass) % len(cases)
					c := cases[i]
					selectPages(c)
					now := time.Now()
					got := readPagedLogits(t, b, seq, ids[n-1])
					elapsed := time.Since(now)
					if err := b.truncateSequence(seq, n-1); err != nil {
						t.Fatal(err)
					}
					if pass == 0 {
						if i == 0 {
							ref = got
						}
						tv := kvBudgetTV(ref, got)
						if !(tv >= 0 && tv <= 1) {
							t.Fatalf("invalid TV %g", tv)
						}
						top := slices.Index(got, slices.Max(got))
						t.Logf("%s TV %.7f top %d %q", c.name, tv, top, tok.Decode([]int{top}))
					} else {
						if i == 0 && !slices.Equal(ref, got) {
							t.Fatal("restoring full history changed logits")
						}
						times[i] = append(times[i], elapsed)
					}
				}
			}
			for i, c := range cases {
				slices.Sort(times[i])
				t.Logf("%s median %.3f ms", c.name, float64(times[i][5]+times[i][6])/2e6)
			}
			// The last prompt page may already contain the answer in its
			// hidden states. Recompute the question with each policy in
			// force from the first question token. Keep the final page
			// private, and never move the RoPE position of a stored key.
			for _, c := range cases {
				if err := b.truncateSequence(seq, n-metalKVPageTokens); err != nil {
					t.Fatal(err)
				}
				selectPages(c)
				var scores []float32
				for _, id := range question {
					scores = readPagedLogits(t, b, seq, int32(id))
				}
				answer := make([]int, 0, outputs)
				for j := range outputs {
					top := slices.Index(scores, slices.Max(scores))
					if top < 0 || math.IsInf(float64(scores[top]), 0) {
						t.Fatal("invalid logits")
					}
					answer = append(answer, top)
					if j+1 < outputs {
						scores = readPagedLogits(t, b, seq, int32(top))
					}
				}
				t.Logf("%s replay %q", c.name, tok.Decode(answer))
			}
		})
	}
}

func kvBudgetTV(a, b []float32) float64 {
	az, bz := qwenTestLogSumExp(a), qwenTestLogSumExp(b)
	var tv float64
	for i, x := range a {
		tv += math.Abs(math.Exp(float64(x)-az) - math.Exp(float64(b[i])-bz))
	}
	return tv / 2
}
