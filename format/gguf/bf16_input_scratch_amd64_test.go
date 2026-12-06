//go:build !race

package gguf

import "testing"

func TestBF16WidenedScratchSteadyState(t *testing.T) {
	input := make([]float32, 8192)
	for i := range input {
		input[i] = float32(i) / 17
	}
	initial, h := widenRawBF16Input(input)
	for i, value := range initial {
		if value != float64(input[i]) {
			t.Fatalf("widened input %d differs", i)
		}
	}
	h.release()
	allocs := testing.AllocsPerRun(30, func() {
		_, h := widenRawBF16Input(input)
		h.release()
	})
	if allocs != 0 {
		t.Fatalf("small scratch uses %v steady-state allocations", allocs)
	}
	_, large := widenRawBF16Input(make([]float32, rawBF16ScratchMaxElements+1))
	if large != nil {
		t.Fatal("oversized scratch was pooled")
	}
}
