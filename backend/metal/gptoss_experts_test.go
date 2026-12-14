//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMetalBiasedMXFP4Experts(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	for _, shape := range []struct{ rows, hidden int }{{3, 96}, {67, 128}} {
		t.Run(fmt.Sprintf("%dx%d", shape.rows, shape.hidden), func(t *testing.T) {
			testMetalBiasedMXFP4Experts(t, shape.rows, shape.hidden)
		})
	}
}

func testMetalBiasedMXFP4Experts(t *testing.T, rows, hidden int) {
	t.Helper()
	const experts, dim, topK = 5, 64, 2
	const scale = 0.9
	data := func(n, seed int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32((i*73+seed*19+i/127)%173-86) / 512
		}
		return x
	}
	quantize := func(out, in, seed int) []byte {
		t.Helper()
		w, err := gguf.Quantize(tensor.WrapFloat32(tensor.Shape{out, in}, data(out*in, seed)), gguf.MXFP4)
		if err != nil {
			t.Fatal(err)
		}
		return w
	}
	weights := make([]gpudecode.MoEExpert, experts)
	for i := range weights {
		weights[i] = gpudecode.MoEExpert{Gate: quantize(hidden, dim, 3*i+1),
			Up: quantize(hidden, dim, 3*i+2), Down: quantize(dim, hidden, 3*i+3)}
	}
	dev := metal.Backend{}
	bank, err := dev.UploadDecodeMoEExperts(weights, dim, hidden, uint32(gguf.MXFP4), uint32(gguf.MXFP4))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = bank.Close() })
	x := data(rows*dim, 7)
	biasGate, biasUp, biasDown := data(experts*hidden, 8), data(experts*hidden, 9), data(experts*dim, 10)
	// Exercise the asymmetric gate clamp and both sides of the up clamp.
	for i := range experts {
		off := i * hidden
		biasGate[off], biasGate[off+1] = 9+float32(i), -8-float32(i)
		biasUp[off], biasUp[off+2] = 9, -9
	}
	logitPatterns := [...]float32{0.8, 1.1, 0.6, 2.4, -0.5, 0.2, -3, 4, 1, 1.5, 5, 4.3, 2, 0, 0.2}
	logits := make([]float32, rows*experts)
	for i := range logits {
		logits[i] = logitPatterns[i%len(logitPatterns)]
	}
	want := data(rows*dim, 11)
	gotBuffer := profileBuffer(t, want)
	var rec gpudecode.Recorder
	var profile backend.RecorderProfile
	if metal.RecorderProfilingAvailable() {
		rec, err = dev.NewDecodeProfilingRecorder(32, &profile)
	} else {
		rec, err = dev.NewDecodeRecorder()
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(rec.Free)
	fused := rec.(interface {
		MoEAddBiasedMXFP4(x, logits, residual, gateBias, upBias, downBias gpudecode.Buffer,
			weights gpudecode.Weight, rows, topK int, scale float32) error
	})
	if err := fused.MoEAddBiasedMXFP4(profileBuffer(t, x), profileBuffer(t, logits), gotBuffer,
		profileBuffer(t, biasGate), profileBuffer(t, biasUp), profileBuffer(t, biasDown),
		bank, rows, topK, scale); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	if len(profile.Events) > 0 {
		grouped := 0
		for _, event := range profile.Events {
			if event.Label == "moe.grouped_mm" {
				grouped++
			}
		}
		wantGrouped := 0
		if rows >= 32 {
			wantGrouped = 3
		}
		if grouped != wantGrouped {
			t.Fatalf("grouped MXFP4 projections = %d, want %d", grouped, wantGrouped)
		}
	}
	got := make([]float32, len(want))
	if err := gotBuffer.DownloadF32(got); err != nil {
		t.Fatal(err)
	}

	project := func(x []float32, weights []byte, bias []float32) []float32 {
		t.Helper()
		out, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, len(x)}, x), weights, gguf.MXFP4, len(bias), len(x))
		if err != nil {
			t.Fatal(err)
		}
		y := out.Storage().F32()
		for i, b := range bias {
			y[i] += b
		}
		return y
	}
	for row := range rows {
		in := x[row*dim:][:dim]
		score := make([]float64, experts)
		for i, v := range logits[row*experts:][:experts] {
			score[i] = float64(v)
		}
		ids, route := nn.TopKGating(score, topK)
		for j, id := range ids {
			w, off := weights[id], id*hidden
			gate := project(in, w.Gate, biasGate[off:][:hidden])
			up := project(in, w.Up, biasUp[off:][:hidden])
			for i := range gate {
				a, b := min(gate[i], 7), max(-7, min(7, up[i]))
				gate[i] = (a / (1 + float32(math.Exp(float64(-1.702*a))))) * (b + 1)
			}
			down := project(gate, w.Down, biasDown[id*dim:][:dim])
			for i, d := range down {
				want[row*dim+i] += (float32(route[j]) * scale) * d
			}
		}
	}
	for i, value := range want {
		if delta := math.Abs(float64(got[i] - value)); !(delta < 3e-5*max(1, math.Abs(float64(value)))) {
			t.Fatalf("result[%d] = %g, CPU = %g", i, got[i], value)
		}
	}
}
