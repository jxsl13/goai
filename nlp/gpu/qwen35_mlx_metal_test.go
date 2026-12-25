//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// TestQuantQwen35MLXMetal runs a Qwen3.5 model loaded from an MLX checkpoint
// on Metal, with its projections in MLX4, and compares prefill and decode
// logits with the CPU model.
func TestQuantQwen35MLXMetal(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	_, _, dir := testutil.WriteQwen35MLX(t)
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := nlp.QuantQwen35FromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	mlx4 := 0
	for _, layer := range ref.Layers {
		if layer.FFN != nil && layer.FFN.Gate.QT == gguf.MLX4 {
			mlx4++
		}
	}
	if mlx4 != len(ref.Layers) {
		t.Fatalf("%d of %d gate projections are MLX4", mlx4, len(ref.Layers))
	}
	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	dec, err := NewQuantQwen35Metal(ref, 32)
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
		if !(maxDiff <= 0.01*max(scale, 1)) {
			t.Fatalf("pos %d: max logit difference %g (scale %g)", pos, maxDiff, scale)
		}
	}
	for _, chunks := range [][]int{{1}, {len(tokens)}, {5, 4, 2, 1}} {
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
}

func TestNewQuantQwen35MetalRejects(t *testing.T) {
	if _, err := NewQuantQwen35Metal(nil, 32); err == nil {
		t.Error("nil model accepted")
	}
	if _, err := NewQuantQwen35Metal(&nlp.QuantQwen35{}, 0); err == nil {
		t.Error("zero context accepted")
	}
}
