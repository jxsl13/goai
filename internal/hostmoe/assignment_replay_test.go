package hostmoe_test

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// TestHostExpertAssignmentReplay replays the routed part of a trained layer
// on the CPU backend used by --n-cpu-moe. Synthetic activations and routing
// weights stay fixed across arms. Only the recorded expert IDs come from the
// original prompt. No other model weights are evaluated.
func TestHostExpertAssignmentReplay(t *testing.T) {
	for _, spec := range []struct {
		name, env, fixture string
		layer, topK        int
	}{
		{"Qwen1", "GOAI_BENCH_QWEN35_GGUF", "qwen35moe-layer1-report-128.routes", 1, 8},
		{"DeepSeek1", "GOAI_BENCH_DEEPSEEK_GGUF", "deepseek2-layer1-report-511.routes", 1, 6},
		{"DeepSeek3", "GOAI_BENCH_DEEPSEEK_GGUF", "deepseek2-layer3-report-511.routes", 3, 6},
	} {
		t.Run(spec.name, func(t *testing.T) {
			path := os.Getenv(spec.env)
			if path == "" {
				t.Skipf("set %s to the local trained checkpoint", spec.env)
			}
			raw, err := gguf.OpenRawModel(path, gguf.LoadMmap)
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			experts := loadReplayLayer(t, raw, spec.layer)
			trace, err := os.ReadFile(filepath.Join(filepath.FromSlash("../../backend/metal/testdata"), spec.fixture))
			if err != nil {
				t.Fatal(err)
			}
			if len(trace) < 64*spec.topK {
				t.Fatal("short expert trace")
			}
			for _, rows := range []int{1, 8, 16, 32, 64} {
				t.Run(fmt.Sprint(rows), func(t *testing.T) {
					replayAssignments(t, experts, trace[:rows*spec.topK], rows, spec.topK)
				})
			}
		})
	}
}

func loadReplayLayer(t *testing.T, raw *gguf.RawFileHandle, layer int) []*nn.QuantSwiGLU {
	t.Helper()
	var bank [][]*nn.QuantLinear
	for _, name := range []string{"gate", "up", "down"} {
		q := raw.Tensors[fmt.Sprintf("blk.%d.ffn_%s_exps.weight", layer, name)]
		if len(q.Shape) != 3 || q.Shape[0] <= 0 || q.Shape[1] <= 0 || q.Shape[2] <= 0 || len(q.Data)%q.Shape[0] != 0 {
			t.Fatal("missing or malformed expert bank", name)
		}
		if len(bank) > 0 && len(bank[0]) != q.Shape[0] {
			t.Fatal("expert bank counts differ")
		}
		stride := len(q.Data) / q.Shape[0]
		weights := make([]*nn.QuantLinear, q.Shape[0])
		for e := range weights {
			weights[e] = &nn.QuantLinear{In: q.Shape[2], Out: q.Shape[1], QT: gguf.QuantType(q.GGType), Weight: q.Data[e*stride : (e+1)*stride]}
		}
		bank = append(bank, weights)
	}
	experts := make([]*nn.QuantSwiGLU, len(bank[0]))
	for i := range experts {
		experts[i] = &nn.QuantSwiGLU{Gate: bank[0][i], Up: bank[1][i], Down: bank[2][i]}
	}
	return experts
}

type replayPlan struct {
	name      string
	routes    [][]hostmoe.Route
	expertIDs []int
}

// The production kernel splits expert indices into equal-sized ranges.
// Padding each row-balanced range to the same number of slots exercises
// the alternate ownership on the identical gather, projection, pool and
// reduction path. No expert is split and the expert order is preserved.
func replayPlans(routes [][]hostmoe.Route, workers int) []replayPlan {
	ids := make([]int, len(routes))
	total := 0
	for i, group := range routes {
		ids[i] = i
		total += len(group)
	}
	plain := replayPlan{"count", routes, ids}
	ends := []int{0}
	acc := 0
	for e, group := range routes {
		acc += len(group)
		if len(ends) < workers && acc*workers >= total*len(ends) {
			ends = append(ends, e+1)
		}
	}
	ends = append(ends, len(routes))
	width := 0
	for i := 1; i < len(ends); i++ {
		width = max(width, ends[i]-ends[i-1])
	}
	weighted := replayPlan{"rows", make([][]hostmoe.Route, width*workers), make([]int, width*workers)}
	for i := 1; i < len(ends); i++ {
		copy(weighted.routes[(i-1)*width:], routes[ends[i-1]:ends[i]])
		copy(weighted.expertIDs[(i-1)*width:], ids[ends[i-1]:ends[i]])
	}
	return []replayPlan{plain, weighted}
}

func replayAssignments(t *testing.T, experts []*nn.QuantSwiGLU, trace []byte, rows, topK int) {
	t.Helper()
	be, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	ctx := backend.NewContext().WithBackend(be)
	x := tensor.New(tensor.F32, tensor.Shape{rows, experts[0].Gate.In})
	rng := rand.New(rand.NewPCG(2450, 1))
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = rng.Float32()*2 - 1
	}
	routes := make([][]hostmoe.Route, len(experts))
	selected := make([]int, 0, topK)
	weights := make([]float64, 0, topK)
	for i, id := range trace {
		if int(id) >= len(experts) {
			t.Fatalf("expert %d exceeds checkpoint bank", id)
		}
		weight := float64(topK-i%topK) / float64(topK*(topK+1)/2)
		routes[id] = append(routes[id], hostmoe.Route{Row: i / topK, Weight: weight})
		if rows == 1 {
			selected = append(selected, int(id))
			weights = append(weights, weight)
		}
	}
	workers := min(runtime.GOMAXPROCS(0), parallel.Workers())
	plans := replayPlans(routes, workers)
	if rows == 1 {
		plans = plans[:1]
	}
	kernel := hostmoe.Select(ctx, x, len(experts))
	if kernel == nil {
		t.Fatal("CPU host expert kernel unavailable")
	}
	var reference []float32
	for round := -1; round < 6; round++ {
		for a := range plans {
			arm := a
			if round%2 == 1 {
				arm = len(plans) - 1 - a
			}
			plan := plans[arm]
			starts := make([]time.Time, len(plan.routes))
			stops := make([]time.Time, len(plan.routes))
			project := func(id int, in *tensor.Tensor) (*tensor.Tensor, error) {
				starts[id] = time.Now()
				out, err := experts[plan.expertIDs[id]].Forward(ctx, in)
				stops[id] = time.Now()
				return out, err
			}
			begin := time.Now()
			var y *tensor.Tensor
			var err error
			if rows == 1 {
				y, err = hostmoe.DecodeRow(x, selected, weights, true, project)
			} else {
				y, err = kernel(x, plan.routes, project)
			}
			duration := time.Since(begin)
			if err != nil {
				t.Fatal(err)
			}
			out := y.Storage().F32()
			if reference == nil {
				reference = slices.Clone(out)
			}
			for i, v := range out {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) || math.Float32bits(v) != math.Float32bits(reference[i]) {
					t.Fatalf("round %d %s output %d differs or is nonfinite", round, plan.name, i)
				}
			}
			if round < 0 {
				continue
			}
			order := make([]int, len(plan.routes))
			for i := range order {
				order[i] = i
			}
			if rows == 1 {
				order = slices.Sorted(slices.Values(selected))
			}
			chunk := (len(order) + workers - 1) / workers
			var elapsed []int64
			for r := range slices.Chunk(order, chunk) {
				var first, last time.Time
				for _, i := range r {
					if !starts[i].IsZero() && (first.IsZero() || starts[i].Before(first)) {
						first = starts[i]
					}
					if stops[i].After(last) {
						last = stops[i]
					}
				}
				elapsed = append(elapsed, last.Sub(first).Microseconds())
			}
			t.Logf("round=%d plan=%s layer_us=%d projection_span_us=%v", round, plan.name, duration.Microseconds(), elapsed)
		}
	}
	// Publish a fingerprint for comparisons between separately built kernels.
	digest := sha256.New()
	var bits [4]byte
	for _, v := range reference {
		binary.LittleEndian.PutUint32(bits[:], math.Float32bits(v))
		digest.Write(bits[:])
	}
	t.Logf("output_f32le_sha256=%x", digest.Sum(nil))

}
