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

// BenchmarkMetalExpertPrefill measures one mapped MoE layer at fixed routes.
// Numeric cases use uniformly sampled scores. Report cases replay trained
// expert assignments with synthetic activations and rank-preserving scores.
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
			names := expertBenchmarkTensors(1)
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
					benchmarkExpertRows(b, bank, rows, shape[2], tc.experts, tc.topK, nil, false)
				})
			}
			if tc.name == "Qwen35MoE" {
				routes, err := os.ReadFile("testdata/qwen35moe-layer1-report-128.routes")
				if err != nil {
					b.Fatal(err)
				}
				if len(routes) != 128*tc.topK {
					b.Fatalf("expected 128 rows of %d expert IDs, got %d bytes", tc.topK, len(routes))
				}
				// Hold the first 127 assignments fixed across the dispatcher crossover.
				b.Run("127_report_prefix", func(b *testing.B) {
					benchmarkExpertRows(b, bank, 127, shape[2], tc.experts, tc.topK, routes[:127*tc.topK], false)
				})
				b.Run("128_report", func(b *testing.B) {
					benchmarkExpertRows(b, bank, 128, shape[2], tc.experts, tc.topK, routes, false)
				})
			}
			if tc.name == "DeepSeekV2Lite" {
				for _, layer := range []int{1, 3} {
					b.Run(fmt.Sprintf("511_report_layer%d", layer), func(b *testing.B) {
						const rows = 511
						path := fmt.Sprintf("testdata/deepseek2-layer%d-report-511.routes", layer)
						routes, err := os.ReadFile(path)
						if err != nil {
							b.Fatal(err)
						}
						if len(routes) != rows*tc.topK {
							b.Fatalf("expected %d trained expert IDs, got %d", rows*tc.topK, len(routes))
						}
						layerBank, err := dev.MapDecodeMoEExperts(raw, expertBenchmarkTensors(layer))
						if err != nil {
							b.Fatal(err)
						}
						defer layerBank.Close()
						benchmarkExpertRows(b, layerBank, rows, shape[2], tc.experts, tc.topK, routes, true)
					})
				}
			}
		})
	}
}

// Compare complete paired-down outputs to batches of at most 31 indexed rows.
// The captured routes exercise experts with one, two, and many selected slots.
func TestQwenPairedExpertDown(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_QWEN35_GGUF")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_BENCH_QWEN35_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dev := metal.Backend{}
	names := [3]string{"blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight"}
	bank, err := dev.MapDecodeMoEExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	const dim, experts, topK = 2048, 256, 8
	routes, err := os.ReadFile("testdata/qwen35moe-layer1-report-128.routes")
	if err != nil {
		t.Fatal(err)
	}
	if len(routes) != 128*topK {
		t.Fatalf("got %d route IDs, want %d", len(routes), 128*topK)
	}
	for _, rows := range []int{32, 127} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			x := make([]float32, rows*dim)
			rng := rand.New(rand.NewPCG(2320, 1))
			for i := range x {
				x[i] = rng.Float32()*2 - 1
			}
			scores := make([]float32, rows*experts)
			for i, id := range routes[:rows*topK] {
				scores[(i/topK)*experts+int(id)] = float32(topK - i%topK)
			}
			checkGroupedExperts(t, bank, x, scores, rows, topK, 0, "moe.paired_down")
		})
	}
}

func expertBenchmarkTensors(layer int) [3]string {
	prefix := fmt.Sprintf("blk.%d.ffn_", layer)
	return [3]string{prefix + "gate_exps.weight", prefix + "up_exps.weight", prefix + "down_exps.weight"}
}

func benchmarkExpertRows(b *testing.B, bank gpudecode.Weight, rows, dim, experts, topK int, routes []byte, rawWeights bool) {
	dev := metal.Backend{}
	rng := rand.New(rand.NewPCG(2320, 1))
	x := make([]float32, rows*dim)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	scores := make([]float32, rows*experts)
	if routes == nil {
		for i := range scores {
			scores[i] = rng.Float32()
		}
	} else {
		// Distinct positive scores replay the captured ranking through the router.
		for i, expert := range routes {
			at := (i/topK)*experts + int(expert)
			if scores[at] != 0 {
				b.Fatalf("expert %d appears twice in row %d", expert, i/topK)
			}
			scores[at] = float32(topK - i%topK)
		}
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
