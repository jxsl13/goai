package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func quantK2HorizonFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantLlama, error) {
	return quantK2HorizonFromGGUF(raw.Metadata, raw.Tensors)
}

func quantK2HorizonFromGGUF(meta map[string]any, weights map[string]gguf.QuantTensor) (*QuantLlama, error) {
	const arch = "k2-horizon"
	const prefix = arch + "."
	for _, key := range []string{"expert_count", "attention.value_expert_count", "attention.value_expert_used_count"} {
		if _, ok := meta[prefix+key]; !ok {
			continue
		}
		count, err := metaInt(meta, prefix+key)
		if err != nil {
			return nil, err
		}
		if count != 0 {
			return nil, fmt.Errorf("nlp: K2 Horizon routed experts are unsupported (%s=%d)", key, count)
		}
	}
	cfg, err := llamaCfgFromGGUFMeta(arch, meta)
	if err != nil {
		return nil, err
	}
	groups := 1
	if _, ok := meta[prefix+"attention.group_norm_groups"]; ok {
		groups, err = metaInt(meta, prefix+"attention.group_norm_groups")
		if err != nil {
			return nil, err
		}
		if groups == 0 {
			groups = 1
		}
	}
	if groups < 1 || cfg.Dim%groups != 0 || cfg.Layers > len(weights) || !(cfg.Eps > 0) || cfg.Eps > math.MaxFloat32 {
		return nil, fmt.Errorf("nlp: invalid K2 Horizon grouped normalization")
	}
	headDim, err := metaOptionalPositiveInt(meta, prefix+"attention.key_length", cfg.Dim/cfg.Heads)
	if err != nil {
		return nil, err
	}
	valueDim, err := metaOptionalPositiveInt(meta, prefix+"attention.value_length", headDim)
	if err != nil {
		return nil, err
	}
	rotary, err := metaOptionalPositiveInt(meta, prefix+"rope.dimension_count", headDim)
	if err != nil {
		return nil, err
	}
	if cfg.Heads%cfg.KVHeads != 0 || headDim != valueDim || rotary != headDim || headDim%2 != 0 ||
		cfg.Heads > math.MaxInt/headDim || cfg.Dim != cfg.Heads*headDim {
		return nil, fmt.Errorf("nlp: incompatible K2 Horizon attention geometry")
	}
	if mode := meta[prefix+"rope.scaling.type"]; mode != nil && mode != "none" {
		return nil, fmt.Errorf("nlp: unsupported K2 Horizon rotary scaling %v", mode)
	}
	for i := range cfg.Layers {
		for _, name := range []string{"attn_q_norm.weight", "attn_k_norm.weight", "attn_gate.weight"} {
			if _, ok := weights[fmt.Sprintf("blk.%d.%s", i, name)]; ok {
				return nil, fmt.Errorf("nlp: unsupported K2 Horizon attention tensor %s in layer %d", name, i)
			}
		}
	}
	model, err := quantLlamaArchFromGGUF(arch, meta, weights, true)
	if err != nil {
		return nil, err
	}
	model.RMSNormGroups = groups
	return model, nil
}

func (m *QuantLlama) normalize(ctx *backend.Context, norm *nn.RMSNorm, x, scratch *tensor.Tensor) (*tensor.Tensor, error) {
	groups := m.RMSNormGroups
	if groups <= 1 {
		return quantRMSNorm(ctx, norm, x, scratch)
	}
	rows, dim := x.Shape()[0], x.Shape()[1]
	if dim%groups != 0 || norm.Gamma.Numel() != dim {
		return nil, fmt.Errorf("nlp: grouped RMSNorm needs %d equal groups across %d features", groups, dim)
	}
	width := dim / groups
	if (ctx == nil || ctx.Recorder == nil && !ctx.HasOpBackendOverrides()) && x.Dtype() == tensor.F32 &&
		x.Device().Kind() == tensor.KindCPU && norm.Gamma.Dtype() == tensor.F32 && norm.Gamma.Device().Kind() == tensor.KindCPU {
		x, gain := x.Contiguous(), norm.Gamma.Contiguous()
		input := x.Storage().F32()[x.Offset():][:x.Numel()]
		g := gain.Storage().F32()[gain.Offset():][:dim]
		out := scratch
		if out == nil || !out.Shape().Equal(x.Shape()) {
			out = tensor.New(tensor.F32, x.Shape())
		}
		dst := out.Storage().F32()[out.Offset():][:out.Numel()]
		for row := range rows {
			for start := 0; start < dim; start += width {
				i := row*dim + start
				rmsNormInto(dst[i:i+width], input[i:i+width], g[start:start+width], float32(norm.Eps))
			}
		}
		return out, nil
	}
	grouped, err := x.Contiguous().Reshape(tensor.Shape{rows * groups, width})
	if err != nil {
		return nil, err
	}
	unit := tensor.Ones(x.Dtype(), tensor.Shape{width})
	normalized, err := exec2(ctx, backend.OpRMSNorm, backend.NormAttrs{Eps: norm.Eps}, grouped, unit)
	if err != nil {
		return nil, err
	}
	flat, err := normalized.Reshape(x.Shape())
	if err != nil {
		return nil, err
	}
	return exec2(ctx, backend.OpMul, nil, flat, norm.Gamma)
}
