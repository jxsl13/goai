//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
)

// BenchmarkMetalExpertPrefill measures one mapped MoE layer with fixed,
// uniformly sampled routes. The 64-token Qwen case exercises indexed dispatch.
// Use a full decoder profile to measure the checkpoint's actual router skew.
func BenchmarkMetalExpertPrefill(b *testing.B) {
	if !metal.Available() {
		b.Skip("Metal unavailable")
	}
	for _, tc := range []struct {
		name, env     string
		experts, topK int
	}{
		{"Qwen35MoE", "GOAI_BENCH_QWEN35_GGUF", 256, 8},
		{"DeepSeekV2Lite", "GOAI_BENCH_DEEPSEEK_GGUF", 64, 6},
	} {
		b.Run(tc.name, func(b *testing.B) {
			path := os.Getenv(tc.env)
			if path == "" {
				b.Skipf("set %s to the %s checkpoint", tc.env, tc.name)
			}
			raw, err := gguf.OpenRawModel(path)
			if err != nil {
				b.Fatal(err)
			}
			defer raw.Close()
			names := [3]string{"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"}
			shape := raw.Tensors[names[0]].Shape
			if len(shape) != 3 || shape[0] != tc.experts {
				b.Skipf("expected %d experts in %s", tc.experts, names[0])
			}
			dev := metal.Backend{}
			bank, err := dev.MapDecodeMoEExperts(raw, names)
			if err != nil {
				b.Fatal(err)
			}
			defer bank.Close()
			for _, rows := range []int{64, 128, 160, 192, 224, 256, 512, 1024} {
				b.Run(fmt.Sprint(rows), func(b *testing.B) {
					benchmarkExpertRows(b, bank, rows, shape[2], tc.experts, tc.topK)
				})
			}
		})
	}
}

func benchmarkExpertRows(b *testing.B, bank gpudecode.Weight, rows, dim, experts, topK int) {
	dev := metal.Backend{}
	rng := rand.New(rand.NewPCG(2320, 1))
	x := make([]float32, rows*dim)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	scores := make([]float32, rows*experts)
	for i := range scores {
		scores[i] = rng.Float32()
	}
	input := profileBuffer(b, x)
	logits := profileBuffer(b, scores)
	out := profileBuffer(b, make([]float32, len(x)))
	step := func() {
		rec, err := dev.NewDecodeRecorder()
		if err != nil {
			b.Fatal(err)
		}
		err = rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, rows, topK, false, false, 1)
		if err == nil {
			err = rec.Finish()
		}
		rec.Free()
		if err != nil {
			b.Fatal(err)
		}
	}
	// Compile the projection pipelines and fault in mapped weights before timing.
	step()
	b.ReportAllocs()
	for b.Loop() {
		step()
	}
	b.ReportMetric(float64(rows*topK), "routes/op")
}
