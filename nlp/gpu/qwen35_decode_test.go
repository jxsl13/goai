package gpu

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func testQuantQwen35Decoder(t *testing.T, fixture func(testing.TB) string, load ggufDecoder) {
	t.Helper()
	raw, err := gguf.OpenRawModel(fixture(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ref, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	if ref.Layers[0].MoE != nil {
		// Long enough to reach the grouped expert path as well as indexed decode.
		for i := len(tokens); i < 40; i++ {
			tokens = append(tokens, (i*13+1)%ref.Config.Vocab)
		}
	}
	dec, err := load(raw, max(32, len(tokens)))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	ctx := nlp.NewQuantProjectionContext(ref.Out)
	st := ref.NewDecodeState()
	want := make([][]float32, len(tokens))
	for i, token := range tokens {
		if want[i], err = ref.DecodeStep(ctx, st, token); err != nil {
			t.Fatal(err)
		}
	}
	vocab := len(want[0])
	check := func(t *testing.T, pos int, got []float32) {
		t.Helper()
		var maxDiff, scale float64
		for i, w := range want[pos] {
			maxDiff = max(maxDiff, math.Abs(float64(got[i]-w)))
			scale = max(scale, math.Abs(float64(w)))
		}
		// Allow rounding from binary16 caches and GPU accumulation order.
		if !(maxDiff <= 0.01*max(scale, 1)) {
			t.Fatalf("pos %d: max logit difference %g (scale %g)", pos, maxDiff, scale)
		}
	}

	// Each schedule splits the sequence into prompt chunks and then decodes
	// one token at a time. Running them back to back also checks that
	// position zero resets the recurrent state. Chunks of two must retain
	// the oldest live row in the convolution history while appending both tokens.
	for _, chunks := range [][]int{
		{1},
		{len(tokens)},
		{5, 4, 2, 1},
		{2, 3, 6},
		{8, 1},
	} {
		t.Run(fmt.Sprint(chunks), func(t *testing.T) {
			pos := 0
			for _, n := range chunks {
				got, err := dec.StepN(tokens[pos:pos+n], pos)
				if err != nil {
					t.Fatal(err)
				}
				for i := range n {
					check(t, pos+i, got[i*vocab:(i+1)*vocab])
				}
				pos += n
			}
			for ; pos < len(tokens); pos++ {
				got, err := dec.Step(tokens[pos], pos)
				if err != nil {
					t.Fatal(err)
				}
				check(t, pos, got)
			}
		})
	}
	// The last-row prefill skips the final feed-forward rows it does not need.
	got, err := dec.StepNLast(tokens[:7], 0)
	if err != nil {
		t.Fatal(err)
	}
	check(t, 6, got)
}
