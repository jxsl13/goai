//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// TestBatchedQuantLlamaMetalWideBatches covers batch widths that take the
// chunked fused projection (24 and 40 rows) and the per-pass expansion
// (260 rows) on mapped weights inside the concurrent recorder. Each row must
// match a serial decoder fed the same tokens.
func TestBatchedQuantLlamaMetalWideBatches(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	// Projections at least 512 wide with 256-aligned inputs reach the
	// wide-batch routes; Q6_K down projections match Q4_K_M checkpoints.
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 256, Ctx: 16, Dim: 512, Heads: 8, KVHeads: 2,
		Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}, func(name string) gguf.QuantType {
		if strings.HasSuffix(name, "ffn_down.weight") {
			return gguf.Q6_K
		}
		return gguf.Q4_K
	})
	serial, err := NewQuantMetalFromGGUF(raw, 8)
	if err != nil {
		t.Fatal(err)
	}
	defer serial.Release()
	const steps = 3
	token := func(row, step int) int32 { return int32((row*7 + step*13 + 1) % 256) }
	for _, rows := range []int{24, 40, 64, 128, 260} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			batch, err := NewBatchedQuantMetalFromGGUF(raw, rows, 8)
			if err != nil {
				t.Fatal(err)
			}
			defer batch.Close()
			seqs := make([]gpudecode.BatchSequence, rows)
			for i := range seqs {
				if seqs[i] = batch.NewSequence(); seqs[i] == nil {
					t.Fatal("sequence admission failed")
				}
			}
			tokens := make([]int32, rows)
			var logits gpudecode.BatchLogits
			for step := range steps {
				for row := range tokens {
					tokens[row] = token(row, step)
				}
				if logits != nil {
					logits.Free()
				}
				if logits, err = batch.Logits(seqs, tokens); err != nil {
					t.Fatal(err)
				}
			}
			defer logits.Free()
			got := make([]float32, logits.Rows()*logits.Cols())
			if err := logits.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			cols := logits.Cols()
			// 256+ rows use binary16 weight expansion, so bound the error
			// over the batch; a misattributed row would be near 100%.
			var se, ss float64
			for row := range rows {
				var want []float32
				for step := range steps {
					if want, err = serial.Step(int(token(row, step)), step); err != nil {
						t.Fatal(err)
					}
				}
				for i, ref := range want {
					v := got[row*cols+i]
					diff := math.Abs(float64(v - ref))
					if math.IsNaN(diff) || diff > 0.03*math.Max(1, math.Abs(float64(ref))) {
						t.Fatalf("row %d, logit %d: batched %g, serial %g", row, i, v, ref)
					}
					se += diff * diff
					ss += float64(ref) * float64(ref)
				}
			}
			if nrmse := math.Sqrt(se / ss); nrmse > 0.004 {
				t.Fatalf("batched logits differ from serial decoding: NRMSE %.3g", nrmse)
			}
		})
	}
}

func TestBatchedQuantLlamaMetalPrefill(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 384, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	t.Run("Ragged", func(t *testing.T) {
		// The third prompt straddles the 512-row packing limit.
		testBatchedMetalPrefill(t, raw, []int{17, 198, 317})
	})
	t.Run("Uniform", func(t *testing.T) {
		testBatchedMetalPrefill(t, raw, []int{64, 64, 64})
	})
}

func testBatchedMetalPrefill(t *testing.T, raw *gguf.RawFileHandle, lengths []int) {
	t.Helper()
	serial, err := NewQuantMetalFromGGUF(raw, 384)
	if err != nil {
		t.Fatal(err)
	}
	defer serial.Release()

	d, err := NewBatchedQuantMetalFromGGUF(raw, 3, 384)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	batch := d.(gpudecode.BatchedLlamaPrefiller)
	active := []gpudecode.BatchSequence{batch.NewSequence(), batch.NewSequence(), batch.NewSequence()}
	prompts := make([][]int32, len(active))
	history := make([][]int, len(active))
	for i, length := range lengths {
		prompts[i] = make([]int32, length)
		for p := range prompts[i] {
			prompts[i][p] = int32(1 + (p*29+i*13)%127)
		}
	}
	for _, chunk := range [][][]int32{prompts, {{7, 9}, {13}, {21, 22, 23}}} {
		got, err := batch.Prefill(active, chunk)
		if err != nil {
			t.Fatal(err)
		}
		for row, prompt := range chunk {
			for _, token := range prompt {
				history[row] = append(history[row], int(token))
			}
			ref, err := serial.StepNLast(history[row], 0)
			if err != nil {
				t.Fatal(err)
			}
			if got[row] != int32(sampling.Argmax(ref)) || active[row].Len() != len(history[row]) {
				t.Fatalf("prefill row %d: unexpected argmax %d or length %d", row, got[row], active[row].Len())
			}
		}
	}
	if _, err := batch.Prefill(active, [][]int32{{1}, {2}, {128}}); err == nil {
		t.Fatal("invalid vocabulary token accepted")
	}
	for row, seq := range active {
		if seq.Len() != len(history[row]) {
			t.Fatal("an invalid prompt changed the sequence length")
		}
	}

	next := []int32{31, 32, 33}
	logits, err := batch.Logits(active, next)
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	got := make([]float32, logits.Rows()*logits.Cols())
	if err := logits.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for row, prefix := range history {
		ref, err := serial.StepNLast(append(prefix, int(next[row])), 0)
		if err != nil {
			t.Fatal(err)
		}
		var sum, energy float64
		for i, want := range ref {
			delta := float64(got[row*logits.Cols()+i] - want)
			sum += delta * delta
			energy += float64(want) * float64(want)
		}
		if nrmse := math.Sqrt(sum / energy); !(nrmse <= 0.004) {
			t.Fatalf("continuation row %d differs from serial decoding: NRMSE %.5g", row, nrmse)
		}
	}
}
