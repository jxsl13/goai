package nlp

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func canUseStatelessBF16Value(ctx *backend.Context, cfg LlamaConfig, kvHeads int) bool {
	if cfg.Heads <= 0 || kvHeads <= 0 || cfg.Dim <= 0 ||
		cfg.Dim%cfg.Heads != 0 || cfg.Heads%kvHeads != 0 || (cfg.Dim/cfg.Heads)%2 != 0 ||
		cfg.rotary != nil || cfg.YaRN != nil || cfg.AttentionMult != 0 || !(cfg.RopeBase == 0 || cfg.RopeBase >= 1 && cfg.RopeBase <= math.MaxFloat64) {
		return false
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok || backend.Default() != cpu {
		return false
	}
	policy, ok := cpu.(interface {
		backend.ResidentQuantMatMuler
		PreferStatelessBF16Value() bool
	})
	if !ok || !policy.PreferStatelessBF16Value() {
		return false
	}
	if ctx == nil {
		return true
	}
	if ctx.Recorder != nil || ctx.Backend != cpu {
		return false
	}
	for _, op := range [...]backend.Op{backend.OpRoPE, backend.OpMHA} {
		if override, ok := ctx.OpBackendOverride(op); ok && override != backend.CPU {
			return false
		}
	}
	return true
}

// A stateless one-token forward has no K/V cache to populate. If both
// skipped projections are provably finite, the one-key softmax is exactly 1.
func statelessBF16Value(ctx *backend.Context, b *QuantBlock, input *tensor.Tensor, cfg LlamaConfig, kvHeads int) (*tensor.Tensor, error) {
	headDim := cfg.Dim / cfg.Heads
	valueDim := kvHeads * headDim
	if b.Wq == nil || b.Wk == nil || b.Wv == nil || b.Bq != nil || b.Bk != nil ||
		b.QNorm != nil || b.KNorm != nil || b.Wq.Out != cfg.Dim ||
		b.Wk.Out != valueDim || b.Wv.Out != valueDim ||
		!nn.ResidentBF16ProjectionsFinite(input, b.Wq, b.Wk) {
		return nil, nil
	}
	v, err := b.Wv.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	v, err = addBiasIf(ctx, v, b.Bv)
	if err != nil {
		return nil, err
	}
	if v.Dtype() != tensor.F32 || !v.Shape().Equal(tensor.Shape{1, valueDim}) || !v.IsContiguous() {
		return nil, nil
	}
	src := v.Storage().F32()[v.Offset():][:valueDim]
	for _, x := range src {
		bits := math.Float32bits(x)
		// The arithmetic attention path adds the value to positive zero.
		if bits == 1<<31 || bits&0x7f800000 == 0x7f800000 {
			return nil, nil
		}
	}
	if cfg.Heads == kvHeads {
		return v, nil
	}
	rep := cfg.Heads / kvHeads
	out := tensor.New(tensor.F32, tensor.Shape{1, cfg.Dim})
	dst := out.Storage().F32()
	for h := range cfg.Heads {
		copy(dst[h*headDim:][:headDim], src[(h/rep)*headDim:][:headDim])
	}
	return out, nil
}
