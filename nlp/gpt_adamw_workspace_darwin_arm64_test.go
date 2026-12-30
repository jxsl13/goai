//go:build cgo || !goexperiment.simd

package nlp_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestGPTAdamWWorkspaceKeepsReturnedLosses(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("CPU backend unavailable")
	}
	provider, ok := cpu.(interface {
		GPTAdamWWorkspaceBackend(tensor.Allocator) backend.Backend
	})
	if !ok || provider.GPTAdamWWorkspaceBackend(tensor.Heap()) == nil {
		t.Skip("M2 training workspace unavailable")
	}

	control, seed := cloneGPTF32(t)
	candidate, _ := cloneGPTF32(t)
	const seq = 128
	for _, model := range []*nlp.GPT{control, candidate} {
		position := tensor.New(tensor.F32, tensor.Shape{seq, model.Config.Dim})
		copy(position.Storage().F32(), model.PosEmb.Storage().F32())
		model.Config.Ctx, model.PosEmb = seq, position
	}
	ctx := backend.NewContext().WithBackend(cpu)
	config := nlp.DefaultGPTAdamWConfig(1e-3, 0.1)
	session, err := candidate.NewAdamWSession(ctx, seq, config)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	params := control.Params()
	optimizer := nn.NewAdamWF32(params, config.LR, config.WeightDecay)
	index := make(map[*tensor.Tensor]int, len(params))
	for i, parameter := range params {
		index[parameter] = i
	}
	tokens := make([]int, seq)
	targets := tensor.New(tensor.F32, tensor.Shape{seq})
	var losses []*tensor.Tensor
	var bits []uint32
	for step := range 3 {
		for i := range tokens {
			tokens[i] = (seed[i%len(seed)] + step) % control.Config.Vocab
			targets.Storage().F32()[i] = float32((tokens[i] + 1) % control.Config.Vocab)
		}
		want, gradients, err := control.LossAndGrad(ctx, tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := optimizer.Step(func(parameter *tensor.Tensor) *tensor.Tensor {
			return gradients[index[parameter]]
		}); err != nil {
			t.Fatal(err)
		}
		got, err := session.Step(tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		losses = append(losses, got)
		bits = append(bits, math.Float32bits(want.Storage().F32()[0]))
	}
	if err := session.Close(); err != nil {
		t.Fatal(err)
	}
	for step, loss := range losses {
		if got := math.Float32bits(loss.Storage().F32()[0]); got != bits[step] {
			t.Fatalf("retained loss %d = %08x, want %08x", step, got, bits[step])
		}
	}
	for i, parameter := range candidate.Params() {
		if !slices.EqualFunc(parameter.Storage().F32(), params[i].Storage().F32(), func(a, b float32) bool {
			return math.Float32bits(a) == math.Float32bits(b)
		}) {
			t.Fatalf("updated parameter %d differs from the control", i)
		}
	}
}
