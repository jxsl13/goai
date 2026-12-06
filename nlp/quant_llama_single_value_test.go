//go:build (goexperiment.simd && (amd64 || arm64)) || (arm64 && bf16resident)

package nlp

import (
	"math"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type singleValueTestRecorder struct{}

func (singleValueTestRecorder) Record(backend.Op, []*tensor.Tensor, []*tensor.Tensor, backend.Attrs) {
}

func TestQuantLlamaStatelessBF16ValueExactlyMatchesAttention(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok || backend.Default() != cpu {
		t.Skip("requires a default CPU backend")
	}
	cfg := LlamaConfig{Vocab: 64, Ctx: 16, Dim: 64, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 128}
	ctx := backend.NewContext().WithBackend(cpu).WithOpBackend(backend.OpMHA, backend.CPU)
	if runtime.GOARCH == "amd64" && (runtime.GOOS != "linux" || runtime.GOMAXPROCS(0) != 4) {
		if canUseStatelessBF16Value(ctx, cfg, cfg.KVHeads) {
			t.Fatal("stateless attention shortcut enabled outside the Linux amd64 four-worker policy")
		}
		return
	}
	dense, err := NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	model, err := QuantizeLlama(dense, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	normalized := tensor.New(tensor.F32, tensor.Shape{1, cfg.Dim})
	for i := range normalized.Storage().F32() {
		normalized.Storage().F32()[i] = float32(i%11-5) / 7
	}
	block := model.Blocks[0]
	if !nn.ResidentBF16ProjectionsFinite(normalized, block.Wq, block.Wk) {
		t.Skip("resident BF16 projections unavailable")
	}
	if !canUseStatelessBF16Value(ctx, cfg, cfg.KVHeads) ||
		canUseStatelessBF16Value(ctx.WithOpBackend(backend.OpRoPE, backend.Ref), cfg, cfg.KVHeads) ||
		canUseStatelessBF16Value(ctx.WithRecorder(singleValueTestRecorder{}), cfg, cfg.KVHeads) {
		t.Fatal("unexpected stateless attention eligibility")
	}
	value, err := statelessBF16Value(ctx, block, normalized, cfg, cfg.KVHeads)
	if err != nil || value == nil {
		t.Fatalf("the bounded attention shortcut did not run: %v", err)
	}

	got, err := model.Forward(ctx, []int{8})
	if err != nil {
		t.Fatal(err)
	}
	want, err := model.Forward(ctx.WithRecorder(singleValueTestRecorder{}), []int{8})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range got.Storage().F32() {
		if math.Float32bits(v) != math.Float32bits(want.Storage().F32()[i]) {
			t.Fatalf("vocabulary column %d: got %v, want %v", i, v, want.Storage().F32()[i])
		}
	}
	normalized.Storage().F32()[0] = float32(math.Inf(1))
	if v, err := statelessBF16Value(ctx, block, normalized, cfg, cfg.KVHeads); v != nil || err != nil {
		t.Fatal("an exceptional activation must use ordinary attention")
	}
}
