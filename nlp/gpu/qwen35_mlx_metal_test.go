//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

// TestQuantQwen35MLXMetal runs Qwen3.5 models loaded from MLX checkpoints
// on Metal, with their projections in MLX4 (the routed one's experts
// included), and compares prefill and decode logits with the CPU model.
func TestQuantQwen35MLXMetal(t *testing.T) {
	for _, c := range []struct {
		name  string
		write func(testing.TB) (map[string]any, map[string]gguf.QuantTensor, string)
	}{{"dense", testutil.WriteQwen35MLX}, {"routed", testutil.WriteQwen35MoEMLX}} {
		t.Run(c.name, func(t *testing.T) { testQuantQwen35MLXMetal(t, c.write) })
	}
}

func testQuantQwen35MLXMetal(t *testing.T, write func(testing.TB) (map[string]any, map[string]gguf.QuantTensor, string)) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	_, _, dir := write(t)
	ck, err := mlx.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := nlp.QuantQwen35FromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	defer ref.Close()
	mlx4, routed := 0, false
	for _, layer := range ref.Layers {
		routed = routed || layer.MoE != nil
		switch {
		case layer.FFN != nil && layer.FFN.Gate.QT == gguf.MLX4:
			mlx4++
		case layer.MoE != nil && layer.MoE.Experts[0].Gate.QT == gguf.MLX4 && layer.MoE.Experts[0].Down.QT == gguf.MLX4:
			mlx4++
		}
	}
	if mlx4 != len(ref.Layers) {
		t.Fatalf("%d of %d gate projections are MLX4", mlx4, len(ref.Layers))
	}
	tokens := []int{3, 17, 42, 5, 63, 0, 29, 11, 8, 50, 21, 34, 2, 60}
	// The routed model takes the GGUF path gollama uses, from the converted
	// metadata and tensors.
	var dec *Decoder
	if routed {
		meta, tensors, err := nlp.Qwen35GGUFFromMLX(ck)
		if err != nil {
			t.Fatal(err)
		}
		meta["qwen35moe.context_length"] = uint32(32)
		dec, err = NewQuantQwen35MetalFromGGUF(&gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Metadata: meta, Tensors: tensors}}, 32)
	} else {
		dec, err = NewQuantQwen35Metal(ref, 32)
	}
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

// The second client diverged when paired FP32 decode followed a half
// prompt projection. Check all 64 winners against widened MLX-LM on
// the one-block report for Branch 1, with Branch 0 running beside it.
func TestMLX4PairedPromptDecode(t *testing.T) {
	b := openMLX4ExpertBatch(t, 2)
	prompt := []int32{
		17656, 220, 16, 13, 357, 14689, 6522, 3790,
		28051, 6265, 11, 30801, 11, 321, 12266, 30459,
		13, 39132, 82, 3150, 33606, 11, 9403, 854,
		11, 5640, 5821, 11, 321, 279, 1324, 314,
		6522, 20406, 13, 2302, 9150, 1330, 10964, 321,
		1830, 836, 22980, 1754, 1936, 13, 24323, 287,
		2426, 264, 2880, 314, 279, 8059, 1433, 748,
		5395, 628, 1716, 9403, 12348, 321, 3019, 836,
		14856, 13, 695, 22791, 279, 1830, 440, 13769,
		9989, 13,
	}
	want := []int32{
		271, 248068, 198, 8160, 579, 264, 7047, 7047,
		8240, 271, 16, 13, 220, 2972, 1847, 7355,
		321, 36189, 2891, 279, 57491, 64700, 198, 262,
		348, 256, 348, 1905, 51595, 24323, 220, 16,
		11, 264, 14689, 6522, 3790, 13, 198, 262,
		348, 256, 348, 3916, 51595, 1326, 18778, 6265,
		11, 30801, 11, 12266, 30459, 13, 198, 262,
		348, 256, 348, 26443, 51595, 15859, 2820, 11,
	}
	other := slices.Clone(prompt)
	other[2] = 15 // Branch 0
	active := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
	for _, seq := range active {
		defer seq.Release()
	}
	last := len(prompt) - 1
	if err := b.prefillBatchCache(active, [][]int32{other[:last], prompt[:last]}); err != nil {
		t.Fatal(err)
	}
	ids := []int32{other[last], prompt[last]}
	for i, expected := range want {
		next, err := b.Decode(active, ids)
		if err != nil {
			t.Fatal(err)
		}
		if next[1] != expected {
			t.Fatalf("position %d: got %d want %d", i+1, next[1], expected)
		}
		ids = next
	}
}
