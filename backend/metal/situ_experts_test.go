//go:build darwin && cgo

package metal

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

var situNames = [5]string{"gate_up", "down", "bias", "gate_scale", "down_scale"}

func TestMetalNVFP4SiTU(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const experts, width, hidden = 67, 256, 128
	weights := make(map[string]gguf.QuantTensor)
	for i, shape := range []tensor.Shape{{experts, 2 * hidden, width}, {experts, width, hidden}} {
		data := make([]byte, shape.Numel()/64*36)
		for j := range data {
			if j%36 < 4 {
				data[j] = byte(16 + (j*73+j/36*31+i*11)%25)
			} else {
				data[j] = byte((j*97 + j/36*43 + i*37) % 256)
			}
		}
		weights[situNames[i]] = gguf.QuantTensor{Data: data, GGType: uint32(gguf.NVFP4), Shape: shape}
	}
	for i, name := range situNames[2:] {
		value := tensor.New(tensor.F32, tensor.Shape{experts})
		for j := range experts {
			if i == 0 {
				value.Storage().F32()[j] = float32(j%11)/40 - 0.125
			} else {
				value.Storage().F32()[j] = float32((j*11+i*7)%29+5) / 32
			}
		}
		data, err := gguf.Quantize(value, gguf.F32)
		if err != nil {
			t.Fatal(err)
		}
		weights[name] = gguf.QuantTensor{Data: data, GGType: uint32(gguf.F32), Shape: value.Shape()}
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: weights}}
	for _, shape := range [][2]int{{1, 1}, {1, 8}, {3, 8}} {
		checkSiTUExperts(t, raw, situNames, "", shape[0], shape[1])
	}
}

func TestMetalMixedQuantSiTUExperts(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	const experts, width, hidden = 9, 256, 96
	weights := make(map[string]gguf.QuantTensor)
	for i, spec := range []struct {
		shape tensor.Shape
		kind  gguf.QuantType
	}{
		{tensor.Shape{experts, 2 * hidden, width}, gguf.Q5_K},
		{tensor.Shape{experts, width, hidden}, gguf.Q8_0},
	} {
		values := tensor.New(tensor.F32, spec.shape)
		for j := range values.Storage().F32() {
			values.Storage().F32()[j] = float32(math.Sin(float64(j)*1.23+float64(i))) * 0.1
		}
		data, err := gguf.Quantize(values, spec.kind)
		if err != nil {
			t.Fatal(err)
		}
		weights[situNames[i]] = gguf.QuantTensor{Data: data, GGType: uint32(spec.kind), Shape: spec.shape}
	}
	model := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Tensors: weights}}
	checkSiTUExperts(t, model, situNames, "", 3, 8)
}

func TestMetalInkling2CheckpointSiTU(t *testing.T) {
	if !Available() {
		t.Skip("Metal unavailable")
	}
	path := os.Getenv("GOAI_TEST_INKLING2_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_INKLING2_GGUF to the pinned checkpoint")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, layer := range []int{0, 20} {
		p := fmt.Sprintf("blk.%d.", layer)
		if _, present := raw.Tensors[p+"ffn_gate_up_exps.weight"]; !present && layer != 0 {
			continue
		}
		names := [5]string{p + "ffn_gate_up_exps.weight", p + "ffn_down_exps.weight", p + "exp_probs_b.bias", p + "ffn_gate_up_exps.scale", p + "ffn_down_exps.scale"}
		t.Run(p, func(t *testing.T) {
			checkSiTUExperts(t, raw, names, p+"ffn_gate_inp.weight", 1, 8)
		})
	}
}

func checkSiTUExperts(t *testing.T, model *gguf.RawFileHandle, names [5]string, routerName string, rows, topK int) {
	t.Helper()
	const scale, beta, linearBeta = 8, 4, 25
	dev := Backend{}
	bank, err := dev.MapDecodeSiTUExperts(model, names)
	if err != nil {
		t.Fatal(err)
	}
	defer bank.Close()
	experts, fused, width := model.Tensors[names[0]].Shape[0], model.Tensors[names[0]].Shape[1], model.Tensors[names[0]].Shape[2]
	hidden := fused / 2
	x, logits := make([]float32, rows*width), make([]float32, rows*experts)
	for i := range x {
		x[i] = float32((i*173)%227-113) / 256
	}
	for row := range rows {
		for j := range experts {
			// Use tied logits on row zero, then move the maximum to later SIMDs.
			if row != 0 {
				logits[row*experts+j] = float32((row*53+j*19)%89-44) / 16
			}
		}
	}
	if routerName != "" {
		router := model.Tensors[routerName]
		projected, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, width}, x), router.Data,
			gguf.QuantType(router.GGType), experts, width)
		if err != nil {
			t.Fatal(err)
		}
		copy(logits, projected.Storage().F32())
	}
	buffer := func(values []float32) *DeviceBuffer {
		t.Helper()
		b, err := NewDeviceBufferF32(values)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(b.Release)
		return b
	}
	xd, ld, od := buffer(x), buffer(logits), buffer(make([]float32, rows*width))
	var profile backend.RecorderProfile
	var rec *Recorder
	if RecorderProfilingAvailable() {
		rec, err = NewProfilingRecorder(8)
	} else {
		rec, err = NewRecorder()
	}
	if err != nil {
		t.Fatal(err)
	}
	defer rec.Free()
	if err := (decodeRecorder{rec}).SiTUExperts(xd, ld, od, bank, rows, topK, scale, beta, linearBeta); err != nil {
		t.Fatal(err)
	}
	if err := rec.Finish(); err != nil {
		t.Fatal(err)
	}
	if RecorderProfilingAvailable() {
		profile, err = rec.Profile()
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, event := range profile.Events {
			names = append(names, event.Label)
		}
		if !slices.Equal(names, []string{"moe.situ.route", "moe.situ.gate_up", "moe.situ.down"}) {
			t.Fatalf("unexpected expert dispatches %v", names)
		}
	}
	actual := make([]float32, rows*width)
	if err := od.DownloadF32(actual); err != nil {
		t.Fatal(err)
	}
	bias := make([]float32, experts)
	gain, downScale := make([]float32, experts), make([]float32, experts)
	for i := range experts {
		gain[i], downScale[i] = 1, 1
	}
	for i, target := range [][]float32{bias, gain, downScale} {
		q, ok := model.Tensors[names[i+2]]
		if !ok {
			continue
		}
		v, err := q.Dequantize()
		if err != nil {
			t.Fatal(err)
		}
		copy(target, v.Storage().F32())
	}
	gate, down := model.Tensors[names[0]], model.Tensors[names[1]]
	proj := func(input []float32, bank gguf.QuantTensor, n, k, id int) []float32 {
		t.Helper()
		stride := len(bank.Data) / experts
		out, err := gguf.QMatMul(tensor.WrapFloat32(tensor.Shape{1, k}, input), bank.Data[id*stride:][:stride], gguf.QuantType(bank.GGType), n, k)
		if err != nil {
			t.Fatal(err)
		}
		return out.Storage().F32()
	}
	sigmoid := func(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
	for row := range rows {
		order, prob := make([]int, experts), make([]float32, experts)
		for j := range experts {
			order[j], prob[j] = j, sigmoid(logits[row*experts+j])
		}
		slices.SortFunc(order, func(i, j int) int {
			x, y := prob[i]+bias[i], prob[j]+bias[j]
			if x > y {
				return -1
			}
			if x < y {
				return 1
			}
			return i - j
		})
		var mass float32 = 1e-20
		for _, id := range order[:topK] {
			mass += prob[id]
		}
		want := make([]float32, width)
		for _, id := range order[:topK] {
			parts := proj(x[row*width:][:width], gate, fused, width, id)
			activation := parts[:hidden]
			for j, g := range activation {
				g *= gain[id]
				u := parts[j+hidden] * gain[id]
				activation[j] = beta * float32(math.Tanh(float64(g/beta))) * sigmoid(g) * linearBeta * float32(math.Tanh(float64(u/linearBeta)))
			}
			projected := proj(activation, down, width, hidden, id)
			factor := prob[id] / mass * scale * downScale[id]
			for i, y := range projected {
				want[i] += y * factor
			}
		}
		var maxError float64
		for i, v := range want {
			got := actual[row*width+i]
			diff := math.Abs(float64(v-got)) / max(1, math.Abs(float64(v)))
			if !(diff <= 2e-4) {
				t.Fatalf("rows=%d topK=%d row=%d col=%d: GPU=%g CPU=%g normalized error=%g", rows, topK, row, i, got, v, diff)
			}
			maxError = max(maxError, diff)
		}
		t.Logf("rows=%d topK=%d row=%d maximum normalized error %g", rows, topK, row, maxError)
	}
}
