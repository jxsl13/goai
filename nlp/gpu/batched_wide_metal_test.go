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
	for _, rows := range []int{24, 40, 260} {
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
