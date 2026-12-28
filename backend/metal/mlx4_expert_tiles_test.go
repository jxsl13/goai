//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
)

// Every row selects eight distinct experts. Alternating the size of
// adjacent groups keeps both the number of routes and the set of
// weights fixed while moving half the experts over a tile boundary.
func mlx4TileScores(hits, skew int) []float32 {
	const experts, topK = 256, 8
	scores := make([]float32, hits*experts/topK*experts)
	row := 0
	for group := range experts / topK {
		n := hits - skew
		if group%2 != 0 {
			n = hits + skew
		}
		for range n {
			for rank := range topK {
				scores[row*experts+group*topK+rank] = float32(rank + 1)
			}
			row++
		}
	}
	return scores
}

func mlx4TileBank(t testing.TB) gpudecode.Weight {
	t.Helper()
	path := os.Getenv("GOAI_TEST_MLX_QWEN36_35B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro timestamps and GOAI_TEST_MLX_QWEN36_35B")
	}
	// Keep the other layers out of memory even with the full checkpoint.
	const prefix = "model.layers.0.mlp.switch_mlp."
	names := [3]string{prefix + "gate_proj.weight", prefix + "up_proj.weight", prefix + "down_proj.weight"}
	ck, err := mlx.Open(path, mlx.WithTensorFilter(func(name string) bool {
		return slices.Contains(names[:], strings.TrimPrefix(name, "language_model."))
	}))
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ck.Tensors["language_model."+names[0]]; ok {
		for i := range names {
			names[i] = "language_model." + names[i]
		}
	}
	gate := ck.Tensors[names[0]]
	if gate.GGType != uint32(gguf.MLX4) || !slices.Equal(gate.Shape, []int{256, 512, 2048}) {
		t.Fatalf("unexpected MLX4 expert bank: type %d shape %v", gate.GGType, gate.Shape)
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Tensors: ck.Tensors}}
	t.Cleanup(func() { raw.Close() })
	bank, err := (metal.Backend{}).MapDecodeMoEExperts(raw, names)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { bank.Close() })
	return bank
}

// Check the actual dispatch before timing. A failed Metal compilation
// can silently route the same workload through the indexed kernel.
func prepareMLX4Tiles(t testing.TB, bank gpudecode.Weight, scores []float32) (gpudecode.Buffer, func()) {
	t.Helper()
	const dim, experts, topK = 2048, 256, 8
	rows := len(scores) / experts
	dev := metal.Backend{}
	rng := rand.New(rand.NewPCG(2363, 1))
	x := make([]float32, rows*dim)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	input, logits := profileBuffer(t, x), profileBuffer(t, scores)
	out := profileBuffer(t, make([]float32, len(x)))
	run := func(r gpudecode.Recorder, err error) {
		if err != nil {
			t.Fatal(err)
		}
		defer r.Free()
		if err := r.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, bank, rows, topK, false, false, 1); err != nil {
			t.Fatal(err)
		}
		if err := r.Finish(); err != nil {
			t.Fatal(err)
		}
	}
	var trace backend.RecorderProfile
	run(dev.NewDecodeProfilingRecorder(32, &trace))
	projections := 0
	for _, event := range trace.Events {
		if event.Label == "moe.grouped_mm" {
			projections++
		}
	}
	if projections != 3 {
		t.Fatalf("got %d grouped projections, want gate, up and down", projections)
	}
	return out, func() { run(dev.NewDecodeRecorder()) }
}

func BenchmarkMLX4ExpertTiles(b *testing.B) {
	bank := mlx4TileBank(b)
	for _, hits := range []int{8, 16, 32} {
		for _, skew := range []int{0, 1} {
			b.Run(fmt.Sprintf("hits=%d/skew=%d", hits, skew), func(b *testing.B) {
				_, run := prepareMLX4Tiles(b, bank, mlx4TileScores(hits, skew))
				// The profiled pass uses a different recorder. Warm the
				// ordinary path and fault in the mapped weights before timing.
				for range 5 {
					run()
				}
				for b.Loop() {
					run()
				}
				b.ReportMetric(float64(hits*256), "routes/op")
			})
		}
	}
}

// Moving one row per pair of groups changes the kernel or tile count
// for its neighbors. Their inputs and selected weights stay identical.
func TestMLX4ExpertTileNeighbors(t *testing.T) {
	bank := mlx4TileBank(t)
	for _, hits := range []int{8, 16, 32} {
		t.Run(fmt.Sprint(hits), func(t *testing.T) {
			const dim = 2048
			eval := func(scores []float32) []float32 {
				out, _ := prepareMLX4Tiles(t, bank, scores)
				got := make([]float32, len(scores)/256*dim)
				if err := out.DownloadF32(got); err != nil {
					t.Fatal(err)
				}
				return got
			}
			even, skew := mlx4TileScores(hits, 0), mlx4TileScores(hits, 1)
			a, b := eval(even), eval(skew)
			moved := 0
			for i := range len(a) / dim {
				if !slices.Equal(even[i*256:(i+1)*256], skew[i*256:(i+1)*256]) {
					moved++
					if slices.Equal(a[i*dim:(i+1)*dim], b[i*dim:(i+1)*dim]) {
						t.Fatalf("rerouted row %d did not change", i)
					}
					continue
				}
				if !slices.Equal(a[i*dim:(i+1)*dim], b[i*dim:(i+1)*dim]) {
					t.Fatalf("unchanged row %d differs across tiles", i)
				}
			}
			if moved != 16 {
				t.Fatalf("moved %d rows, want 16", moved)
			}
		})
	}
}

func TestMLX4TileScores(t *testing.T) {
	for _, hits := range []int{8, 16, 32} {
		for _, skew := range []int{0, 1} {
			var counts [256]int
			for scores := range slices.Chunk(mlx4TileScores(hits, skew), 256) {
				rank := 0
				for expert, score := range scores {
					if score != 0 {
						counts[expert]++
						rank++
						if score != float32(rank) {
							t.Fatalf("expert %d has score %g, want %d", expert, score, rank)
						}
					}
				}
				if rank != 8 {
					t.Fatalf("got %d selected experts, want 8", rank)
				}
			}
			for i, count := range counts {
				if count != hits-skew && count != hits+skew {
					t.Fatalf("expert %d: %d hits, want %d ± %d", i, count, hits, skew)
				}
			}
		}
	}
}
