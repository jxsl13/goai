//go:build darwin && cgo

package gpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// TestQuantQwen35Metal checks the Metal decoder against the host reference
// over enough tokens to cycle the conv window, grow the recurrent state and
// attend over several cached keys, then restarts at position zero to check
// that the recurrent state resets.
func TestQuantQwen35Metal(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	ref, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	dec, err := NewQuantQwen35MetalFromGGUF(raw, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()

	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50}
	ctx := nlp.NewQuantProjectionContext(ref.Out)
	for run := range 2 {
		st := ref.NewDecodeState()
		for pos, token := range tokens {
			want, err := ref.DecodeStep(ctx, st, token)
			if err != nil {
				t.Fatal(err)
			}
			got, err := dec.Step(token, pos)
			if err != nil {
				t.Fatal(err)
			}
			var maxDiff, scale float64
			for i := range want {
				maxDiff = max(maxDiff, math.Abs(float64(got[i]-want[i])))
				scale = max(scale, math.Abs(float64(want[i])))
			}
			// The GPU path stores keys and values in binary16 and quantizes
			// activations differently, so allow 1% of the logit range.
			if maxDiff > 0.01*max(scale, 1) {
				t.Fatalf("run %d pos %d: max logit difference %g (scale %g)", run, pos, maxDiff, scale)
			}
		}
	}
}
