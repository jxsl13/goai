//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedMetalSquaredReLUExperts(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	// Exercise the direct/staged crossover and a second tile with one row.
	t.Run("boundaries", func(t *testing.T) { testMappedMetalSquaredReLUExperts(t, 37, 128, true, []int{7, 8, 9, 17, 33}) })
	t.Run("indexed", func(t *testing.T) { testMappedMetalSquaredReLUExperts(t, 3, 96, false, nil) })
	t.Run("grouped", func(t *testing.T) { testMappedMetalSquaredReLUExperts(t, 67, 128, true, nil) })
}

func testMappedMetalSquaredReLUExperts(t *testing.T, rows, hidden int, grouped bool, hits []int) {
	t.Helper()
	const experts, dim, topK = 5, 64, 2
	const scale = 2.5
	const upName, downName = "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"
	data := func(n, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32((i*73+seed*19+i/127)%173-86) / 256
		}
		return out
	}
	weights := map[string]*tensor.Tensor{
		upName:   tensor.WrapFloat32(tensor.Shape{experts, hidden, dim}, data(experts*hidden*dim, 1)),
		downName: tensor.WrapFloat32(tensor.Shape{experts, dim, hidden}, data(experts*dim*hidden, 2)),
	}
	f, err := os.Create(filepath.Join(t.TempDir(), "experts.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	writeErr := gguf.WriteQuantized(f, &gguf.File{Version: 3, Tensors: weights},
		map[string]gguf.QuantType{upName: gguf.Q4_0, downName: gguf.Q4_0})
	closeErr := f.Close()
	if writeErr != nil || closeErr != nil {
		t.Fatalf("write expert banks: %v, close: %v", writeErr, closeErr)
	}
	raw, err := gguf.OpenRawModel(f.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dev := metal.Backend{}
	bank, err := dev.MapDecodeSquaredReLUExperts(raw, upName, downName)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()

	x := data(rows*dim, 3)
	scores := [...]float32{0.8, 1.1, 0.6, 2.4, -0.5, 0.2, -3, 4, 1, 1.5, 5, 4.3, 2, 0, 0.2}
	logits := make([]float32, rows*experts)
	for i := range logits {
		logits[i] = scores[(i+i/len(scores))%len(scores)]
	}
	if hits != nil {
		// Distribute two routes per token. No expert spans more than one
		// full rotation, so a token cannot select the same expert twice.
		for i := range logits {
			logits[i] = -10
		}
		slot := 0
		for expert, count := range hits {
			if count > rows {
				t.Fatal("duplicate route")
			}
			for range count {
				logits[slot%rows*experts+expert] = float32(2 - slot/rows)
				slot++
			}
		}
		if slot != rows*topK {
			t.Fatal("incomplete routing fixture")
		}
	}
	bias := []float32{0.15, 0, -0.2, 0.03, 0.17}
	xb, lb, bb := profileBuffer(t, x), profileBuffer(t, logits), profileBuffer(t, bias)
	project := func(row []float32, name string, out, expert int) []float32 {
		t.Helper()
		w := raw.Tensors[name].Data
		size := len(w) / experts
		y, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, len(row)}, row),
			w[expert*size:][:size], gguf.Q4_0, out, len(row))
		if err != nil {
			t.Fatal(err)
		}
		return y.Storage().F32()
	}
	for _, normalize := range []bool{false, true} {
		t.Run(fmt.Sprint(normalize), func(t *testing.T) {
			want := data(rows*dim, 4)
			out := profileBuffer(t, want)
			checkSquaredExpertRoute(t, dev, xb, lb, out, bb, bank, rows, topK, normalize, scale, grouped)
			got := make([]float32, len(want))
			if err := out.DownloadF32(got); err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				var probability [experts]float32
				var biased [experts]float64
				for e, z := range logits[row*experts:][:experts] {
					probability[e] = float32(1 / (1 + math.Exp(-float64(z))))
					biased[e] = float64(probability[e] + bias[e])
				}
				ids, _ := nn.TopKGating(biased[:], topK)
				total := float32(1)
				if normalize {
					total = probability[ids[0]] + probability[ids[1]]
				}
				for _, expert := range ids {
					up := project(x[row*dim:][:dim], upName, hidden, expert)
					for i, v := range up {
						a := max(v, 0)
						up[i] = a * a
					}
					down := project(up, downName, dim, expert)
					for i, v := range down {
						want[row*dim+i] += scale * probability[expert] / total * v
					}
				}
			}
			for i, v := range want {
				if delta := math.Abs(float64(got[i] - v)); !(delta < 3e-5*max(1, math.Abs(float64(v)))) {
					t.Fatalf("output[%d] = %g, CPU = %g", i, got[i], v)
				}
			}
		})
	}
}

func TestMetalSquaredReLURecorder(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	input := profileBuffer(t, []float32{-8, -2, 0, 0.5, 2, 8})
	record, err := (metal.Backend{}).NewDecodeRecorderPool()(true)
	if err != nil {
		t.Fatal(err)
	}
	defer record.Free()
	if err := record.Unary(input, input, gpudecode.UnaryReLU2); err != nil {
		t.Fatal(err)
	}
	if err := record.Finish(); err != nil {
		t.Fatal(err)
	}
	want := [6]float32{0, 0, 0, 0.25, 4, 64}
	var got [len(want)]float32
	if err := input.DownloadF32(got[:]); err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("Metal squared ReLU = %v, want %v", got, want)
	}
}

func checkSquaredExpertRoute(t *testing.T, dev metal.Backend, xb, lb, out, bb gpudecode.Buffer, bank gpudecode.Weight, rows, topK int, normalize bool, scale float32, grouped bool) {
	t.Helper()
	var err error
	var rec gpudecode.Recorder
	var profile backend.RecorderProfile
	profiled := metal.RecorderProfilingAvailable()
	if profiled {
		rec, err = dev.NewDecodeProfilingRecorder(32, &profile)
	} else {
		rec, err = dev.NewDecodeRecorder()
	}
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	m := rec.(interface {
		MoEAddSquaredReLU(x, logits, residual, bias gpudecode.Buffer, weights gpudecode.Weight,
			rows, topK int, normalize bool, scale float32) error
	})
	if err := m.MoEAddSquaredReLU(xb, lb, out, bb, bank, rows, topK, normalize, scale); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	groupedPasses := 0
	for _, event := range profile.Events {
		if event.Label == "moe.grouped_mm" {
			groupedPasses++
		}
	}
	if profiled && ((grouped && groupedPasses != 2) || (!grouped && groupedPasses != 0)) {
		t.Fatalf("grouped=%t dispatched %d grouped expert projections", grouped, groupedPasses)
	}
}

// Hold the first eleven tokens and their weights fixed while new rows
// move their experts across the direct and staged tile boundary.
func TestLightningExpertCrossover(t *testing.T) {
	path := os.Getenv("GOAI_TEST_NEMOTRON_LIGHTNING")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and Lightning 30B-A3B Q4_0")
	}
	requireMetalProfile(t)
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dev := metal.Backend{}
	bank, err := dev.MapDecodeSquaredReLUExperts(raw, "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight")
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	const dim, experts, topK = 2688, 128, 6
	var ref []float32
	for _, rows := range []int{11, 12, 16, 17, 64, 85, 86} {
		x := make([]float32, rows*dim)
		for i := range x {
			x[i] = float32((i*73+i/127)%173-86) / 128
		}
		logits := make([]float32, rows*experts)
		for row := range rows {
			for i := range topK {
				logits[row*experts+(row%2)*topK+i] = float32(i + 1)
			}
		}
		got := make([]float32, len(x))
		out := profileBuffer(t, got)
		checkSquaredExpertRoute(t, dev, profileBuffer(t, x), profileBuffer(t, logits), out, profileBuffer(t, make([]float32, experts)), bank, rows, topK, true, 2.5, rows >= 12)
		if err := out.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		if ref == nil {
			ref = got
			continue
		}
		var energy, delta float64
		for i, want := range ref {
			diff := float64(got[i] - want)
			delta += diff * diff
			energy += float64(want) * float64(want)
		}
		if rel := math.Sqrt(delta / energy); !(rel < 1e-4) {
			t.Fatalf("%d rows: relative error %g", rows, rel)
		}
	}
}
