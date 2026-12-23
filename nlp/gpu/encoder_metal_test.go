//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
)

// Recompute the same shared prefix and each private suffix separately, as
// the original in-group implementation does. Compare every normalized
// feature and count actual Metal recorder acquisitions in the new path.
func checkEncoderSubmissions(t *testing.T, raw *gguf.RawFileHandle, limit int) {
	t.Helper()
	open := func() *causalMetalEncoder {
		e, err := NewMetalEncoderFromGGUF(raw, limit)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(e.Release)
		return e.(*causalMetalEncoder)
	}
	cached, reference := open(), open()
	d := reference.decoder
	submits := 0
	acquire := cached.decoder.ops.newRecorder
	cached.decoder.ops.newRecorder = func() (recorder, error) { submits++; return acquire() }
	// Inputs share exactly one standalone prefix. Fork it at the last
	// token, extend the boundary, and return to it after another prompt.
	prefix := make([]int, 32)
	for i := range prefix {
		prefix[i] = (7*i + 11) % d.v
	}
	fork := slices.Clone(prefix)
	fork[31] = (fork[31] + 1) % d.v
	docs := func(p []int) [][]int {
		return [][]int{
			append(slices.Clone(p), 3, 5, 7), append(slices.Clone(p), 6),
			append(slices.Clone(p), 4, 2), append(slices.Clone(p), 1, 3, 8, 2),
		}
	}
	newer := append(slices.Clone(prefix), 9)
	check := func(inputs [][]int, common, calls int) {
		t.Helper()
		before := submits
		rows, err := cached.ForwardLastBatch(inputs)
		if err != nil {
			t.Fatal(err)
		}
		if got := submits - before; got != calls {
			t.Fatalf("shared %d: %d submissions, want %d", common, got, calls)
		}
		if common > 0 {
			if err := d.runPrefillChunk(inputs[0][:common], 0, true, true, prefillResult{}); err != nil {
				t.Fatal(err)
			}
		}
		for i, tokens := range inputs {
			want := make([]float32, d.d)
			if err := d.runPrefillChunk(tokens[common:], common, true, false, prefillResult{hidden: want}); err != nil {
				t.Fatal(err)
			}
			for j, v := range rows[i] {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(want[j]) {
					t.Fatalf("input %d feature %d got %g, independent suffix %g", i, j, v, want[j])
				}
			}
		}
		// Outputs are owned by the caller, including results of an exact hit.
		rows[len(rows)-1][0] = float32(math.NaN())
	}
	first := docs(prefix)
	check(first, 32, 2)
	check(first, 32, 1)
	check(append(slices.Clone(first), first...), 32, 2)
	check(first[3:], 32, 0)
	if _, err := cached.ForwardLastBatch([][]int{{d.v}}); err == nil {
		t.Fatal("accepted invalid token")
	}
	check(first[3:], 32, 0)
	// A caller can reuse and mutate its token slice after returning.
	first[3][0] = fork[31]
	check(docs(fork), 32, 2)
	check(docs(newer), 33, 2)
	check(docs(prefix), 32, 2)
	other := []int{3, 5, 9}
	check([][]int{other}, 0, 1)
	if _, err := cached.ForwardBatch([][]int{other}); err != nil {
		t.Fatal(err)
	}
	check([][]int{other}, 0, 1)
	// A unary fork learns the same standalone boundary a two-input batch uses.
	a, b := docs(prefix)[0], docs(prefix)[1]
	check([][]int{a}, generation.SharedPrefix(other, a[:len(a)-1]), 1)
	check([][]int{b}, 32, 2)
	check([][]int{a}, 32, 1)
}

// Set GOAI_QWEN3_ENCODER_GGUF to a trained reranker or embedding checkpoint.
func TestQwen3EncoderTrainedSubmissions(t *testing.T) {
	path := os.Getenv("GOAI_QWEN3_ENCODER_GGUF")
	if path == "" {
		t.Skip("requires a Qwen3 encoding checkpoint")
	}
	raw, err := gguf.OpenRawModelShards(path, nil, gguf.LoadMmap)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	checkEncoderSubmissions(t, raw, 128)
}
