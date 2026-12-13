//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestBatchedQwen35Metal(t *testing.T) {
	testBatchedQwen35Metal(t, testutil.WriteQwen35GGUF, []int{1, 2, 4, 8})
}

func TestBatchedQwen35MoEMetal(t *testing.T) {
	testBatchedQwen35Metal(t, testutil.WriteQwen35MoEGGUF, []int{2})
}

func testBatchedQwen35Metal(t *testing.T, fixture func(testing.TB) string, sizes []int) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(fixture(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, n := range sizes {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			batch, err := NewBatchedMetalFromGGUF(raw, n, 24)
			if err != nil {
				t.Fatal(err)
			}
			defer batch.Close()
			active := make([]gpudecode.BatchSequence, n)
			serial := make([]*Decoder, n)
			prompts, tokens := make([][]int32, n), make([]int32, n)
			for i := range n {
				active[i] = batch.NewSequence()
				if active[i] == nil {
					t.Fatalf("no sequence for slot %d", i)
				}
				defer active[i].Release()
				serial[i], err = NewQuantQwen35MetalFromGGUF(raw, 24)
				if err != nil {
					t.Fatal(err)
				}
				defer serial[i].Release()
				prompt := make([]int, 1+i%5)
				for j := range prompt {
					prompt[j] = (5 + 13*i + 3*j) % testutil.Qwen35Fixture.Vocab
					prompts[i] = append(prompts[i], int32(prompt[j]))
				}
				logits, err := serial[i].StepNLast(prompt, 0)
				if err != nil {
					t.Fatal(err)
				}
				tokens[i] = int32(sampling.Argmax(logits))
			}
			initial, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts)
			if err != nil {
				t.Fatal(err)
			}
			for i, token := range initial {
				if token != tokens[i] || active[i].Len() != len(prompts[i]) {
					t.Fatalf("sequence %d prefill returned %d at length %d, want %d at length %d",
						i, token, active[i].Len(), tokens[i], len(prompts[i]))
				}
			}
			for step := range 5 {
				// Reorder slots to catch recurrence keyed on batch rows instead of slots.
				ordered := make([]gpudecode.BatchSequence, n)
				input := make([]int32, n)
				for i := range n {
					slot := (i + step) % n
					ordered[i], input[i] = active[slot], tokens[slot]
				}
				logits, err := batch.Logits(ordered, input)
				if err != nil {
					t.Fatal(err)
				}
				data := make([]float32, logits.Rows()*logits.Cols())
				err = logits.DownloadF32(data)
				logits.Free()
				if err != nil {
					t.Fatal(err)
				}
				for i, seq := range ordered {
					slot := (i + step) % n
					pos := seq.Len() - 1
					want, err := serial[slot].Step(int(input[i]), pos)
					if err != nil {
						t.Fatal(err)
					}
					row := data[i*len(want):][:len(want)]
					for j, v := range want {
						if !(math.Abs(float64(row[j]-v)) <= 0.01*max(1, math.Abs(float64(v)))) {
							t.Fatalf("step %d slot %d logit %d: got %g, standalone %g", step, slot, j, row[j], v)
						}
					}
					tokens[slot] = int32(sampling.Argmax(want))
					if got := int32(sampling.Argmax(row)); got != tokens[slot] {
						t.Fatalf("step %d slot %d: got token %d, standalone %d", step, slot, got, tokens[slot])
					}
				}
			}
			active[0].Release()
			reused := batch.NewSequence()
			if reused == nil || reused.Len() != 0 {
				t.Fatal("released slot could not be reused at position zero")
			}
			defer reused.Release()
			if _, err := batch.Decode(active[:1], []int32{9}); err == nil {
				t.Fatal("stale handle was accepted")
			}
			// Compare a reset slot and, when available, an untouched continuing slot.
			slots, input := []gpudecode.BatchSequence{reused}, []int32{9}
			if n > 1 {
				slots, input = append(slots, active[1]), append(input, tokens[1])
			}
			got, err := batch.Decode(slots, input)
			if err != nil {
				t.Fatal(err)
			}
			for i, token := range got {
				want, err := serial[i].Step(int(input[i]), slots[i].Len()-1)
				if err != nil {
					t.Fatal(err)
				}
				if expected := int32(sampling.Argmax(want)); token != expected {
					t.Fatalf("after slot reuse, row %d: got token %d, standalone %d", i, token, expected)
				}
			}
		})
	}
}
