//go:build darwin && cgo

package gpu

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// Retain the same projection methods and weights while exercising the ordinary
// path for a projection whose row-tiling behavior is unknown to the decoder.
type fullBatchLinear struct{ linear }

func TestFinalProjectionRowsPreservePrefillAndCache(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	t.Run("Q4_K", func(t *testing.T) {
		testFinalProjectionRowsPreservePrefillAndCache(t, gguf.Q4_K, 8, []int{15, 16, 25, 32, 33, 128})
	})
	t.Run("Q8_0", func(t *testing.T) {
		testFinalProjectionRowsPreservePrefillAndCache(t, gguf.Q8_0, 128, []int{255, 256, 319})
	})
	// Below 256 rows these formats decode in place, above they expand.
	for _, quant := range []gguf.QuantType{gguf.Q4_0, gguf.Q4_1, gguf.Q5_0, gguf.Q5_1, gguf.Q2_K, gguf.Q3_K, gguf.Q5_K} {
		t.Run(fmt.Sprint(quant), func(t *testing.T) {
			testFinalProjectionRowsPreservePrefillAndCache(t, quant, 256, []int{255, 256, 319, 511, 512, 575})
		})
	}
}

func testFinalProjectionRowsPreservePrefillAndCache(t *testing.T, quantType gguf.QuantType, tile int, batches []int) {
	t.Helper()
	device := metal.DeviceName()
	m2 := strings.HasPrefix(device, "Apple M2")
	t.Logf("Metal device %q", device)

	model, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 96, Ctx: slices.Max(batches) + 32, Dim: 512, Heads: 8, KVHeads: 2, Layers: 2, Hidden: 768, Eps: 1e-5,
	}, 19)
	if err != nil {
		t.Fatal(err)
	}
	quant, err := nlp.QuantizeLlama(model, quantType)
	if err != nil {
		t.Fatal(err)
	}
	defer quant.Close()
	d, err := NewQuantF16KV(quant)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	last := &d.blocks[len(d.blocks)-1]
	wo := last.wo

	for _, rows := range batches {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			prompt := make([]int, rows)
			for i := range prompt {
				prompt[i] = 1 + (13*i)%(d.v-1)
			}
			forward := func(output linear) (prefill, next []float32) {
				t.Helper()
				last.wo = output
				if _, err := d.StepNLast([]int{5, 1, 4}, 0); err != nil {
					t.Fatal(err)
				}
				prefill, err := d.StepNLast(prompt, 3)
				if err != nil {
					t.Fatal(err)
				}
				next, err = d.Step(11, 3+rows)
				if err != nil {
					t.Fatal(err)
				}
				return prefill, next
			}
			before, nextBefore := forward(fullBatchLinear{wo})
			if got := d.finalProjectionRows(last, rows); got != rows {
				t.Fatalf("unrecognized output projection reduced %d rows to %d", rows, got)
			}
			after, nextAfter := forward(wo)
			wantRows := rows
			if m2 && rows >= 2*tile {
				wantRows = tile
			}
			if got := d.finalProjectionRows(last, rows); got != wantRows {
				t.Fatalf("final projection uses %d rows, want %d", got, wantRows)
			}
			if !slices.Equal(before, after) {
				t.Fatal("last prompt logits differ from full-batch execution")
			}
			if !slices.Equal(nextBefore, nextAfter) {
				t.Fatal("next token logits differ after appending the prompt to the cache")
			}
		})
	}
	// A runtime control can change the projection's precision after construction.
	metal.SetQ4KDequantGemmF16(false)
	defer metal.SetQ4KDequantGemmF16(true)
	if got := d.finalProjectionRows(last, 32); got != 32 {
		t.Fatalf("disabled f16 route reduced 32 rows to %d", got)
	}
}

func TestBF16FinalProjectionPreservesMappedPrefillAndCache(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 96, Ctx: 160, Dim: 1024,
		Heads: 16, KVHeads: 2, Layers: 1, Hidden: 1536, Eps: 1e-5, RopeBase: 10000},
		func(string) gguf.QuantType { return gguf.BF16 })
	d, err := NewQuantMetalFromGGUF(raw, 160)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	last := &d.blocks[len(d.blocks)-1]
	wo := last.wo
	for _, tc := range []struct{ rows, want int }{{127, 127}, {128, 64}, {129, 64}} {
		if got := d.finalProjectionRows(last, tc.rows); got != tc.want {
			t.Fatalf("final projection uses %d rows for prompt %d, want %d", got, tc.rows, tc.want)
		}
	}
	const rows = 129
	prompt := make([]int, rows)
	for i := range prompt {
		prompt[i] = 1 + (13*i)%(d.v-1)
	}
	forward := func(output linear) (prefill, next []float32) {
		t.Helper()
		last.wo = output
		if _, err := d.StepNLast([]int{5, 1, 4}, 0); err != nil {
			t.Fatal(err)
		}
		prefill, err := d.StepNLast(prompt, 3)
		if err != nil {
			t.Fatal(err)
		}
		next, err = d.Step(11, 3+rows)
		if err != nil {
			t.Fatal(err)
		}
		return prefill, next
	}
	before, nextBefore := forward(fullBatchLinear{wo})
	after, nextAfter := forward(wo)
	if !slices.Equal(before, after) {
		t.Fatal("last prompt logits differ from full-batch execution")
	}
	if !slices.Equal(nextBefore, nextAfter) {
		t.Fatal("next token logits differ after appending the prompt to the cache")
	}
}
