package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// LlamaHFOptions selects the precision and physical layout of a loaded
// Llama model. Its zero value uses dense float64 parameters.
type LlamaHFOptions struct {
	// Dtype selects float32 or float64 for every parameter. Zero selects float64.
	Dtype tensor.Dtype
	// KeepProjectionLayout stores projection rows in checkpoint order [out, in].
	// The model sees [in, out] transpose views of its own copies. Native BLAS
	// can multiply these views directly. For backends that materialize such
	// views, leave this false to prepare dense [in, out] weights once at load.
	KeepProjectionLayout bool
}

// LlamaFromHF builds a Llama from a Hugging Face checkpoint's tensor map (the
// weights of transformers' LlamaForCausalLM, as loaded by safetensors.Load or
// pytorch.Load). It is the HF-named counterpart of [LlamaFromGGUF]: the config
// (Heads, KVHeads, Eps, RopeBase, Ctx) comes from the checkpoint's config.json
// and is passed in cfg; the dimensions (Dim, Vocab, Layers, Hidden) are inferred
// from the tensors.
//
// HF stores each projection as torch [out, in]; GoAI wants [in, out], so every
// weight is transposed (as in LlamaFromGGUF). GoAI's rotary embedding pairs
// element i with i+headDim/2 — the same split-half convention as HF's
// rotate_half — so the q/k projections need no row permutation (unlike the GGUF
// path, whose weights llama.cpp pre-permutes; §R93).
func LlamaFromHF(ts map[string]*tensor.Tensor, cfg LlamaConfig) (*Llama, error) {
	return LlamaFromHFWithOptions(ts, cfg, LlamaHFOptions{})
}

// LlamaFromHFWithOptions builds a model with the requested parameter precision
// and projection layout. Like LlamaFromHF it owns its parameters, including
// a separate output projection when the checkpoint omits lm_head.weight.
func LlamaFromHFWithOptions(ts map[string]*tensor.Tensor, cfg LlamaConfig, opts LlamaHFOptions) (*Llama, error) {
	if opts.Dtype == tensor.Invalid {
		opts.Dtype = tensor.F64
	}
	if opts.Dtype != tensor.F32 && opts.Dtype != tensor.F64 {
		return nil, fmt.Errorf("nlp: unsupported HF Llama parameter dtype %v", opts.Dtype)
	}
	norm := func(t *tensor.Tensor) *nn.RMSNorm { return &nn.RMSNorm{Gamma: t.Cast(opts.Dtype), Eps: cfg.Eps} }

	tok, ok := ts["model.embed_tokens.weight"]
	if !ok || tok == nil {
		return nil, fmt.Errorf("nlp: HF Llama missing model.embed_tokens.weight")
	}
	if tok.Ndim() != 2 {
		return nil, fmt.Errorf("nlp: model.embed_tokens.weight must be 2-D, got %v", tok.Shape())
	}
	cfg.Vocab, cfg.Dim = tok.Shape()[0], tok.Shape()[1]
	if cfg.Heads <= 0 {
		return nil, fmt.Errorf("nlp: LlamaFromHF needs cfg.Heads")
	}

	// Count layers by probing model.layers.N.
	layers := 0
	for {
		if _, ok := ts[fmt.Sprintf("model.layers.%d.self_attn.q_proj.weight", layers)]; !ok {
			break
		}
		layers++
	}
	if layers == 0 {
		return nil, fmt.Errorf("nlp: HF Llama has no model.layers.*")
	}
	cfg.Layers = layers
	m := &Llama{Config: cfg, TokEmb: tok.Cast(opts.Dtype), Blocks: make([]*LlamaBlock, 0, layers)}

	//perfscan:ignore PS3060 model-load weight transpose over layers, one-time
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d.", l)
		requiredNorm := func(name string) (*nn.RMSNorm, error) {
			t := ts[p+name]
			if t == nil {
				return nil, fmt.Errorf("nlp: HF Llama missing %s%s", p, name)
			}
			return norm(t), nil
		}
		projection := func(name string) (*tensor.Tensor, error) { return opts.projection(ts[p+name], p+name) }
		wq, err := projection("self_attn.q_proj.weight")
		if err != nil {
			return nil, err
		}
		wk, err := projection("self_attn.k_proj.weight")
		if err != nil {
			return nil, err
		}
		wv, err := projection("self_attn.v_proj.weight")
		if err != nil {
			return nil, err
		}
		wo, err := projection("self_attn.o_proj.weight")
		if err != nil {
			return nil, err
		}
		an, err := requiredNorm("input_layernorm.weight")
		if err != nil {
			return nil, err
		}
		fn, err := requiredNorm("post_attention_layernorm.weight")
		if err != nil {
			return nil, err
		}
		gate, err := projection("mlp.gate_proj.weight")
		if err != nil {
			return nil, err
		}
		up, err := projection("mlp.up_proj.weight")
		if err != nil {
			return nil, err
		}
		down, err := projection("mlp.down_proj.weight")
		if err != nil {
			return nil, err
		}
		// Optional Qwen2-family q/k/v projection biases (o_proj has none).
		bias := func(name string) *tensor.Tensor {
			if t := ts[p+name]; t != nil {
				return t.Cast(opts.Dtype)
			}
			return nil
		}
		// Optional Qwen3/OLMo2 per-head QK-norm gains.
		qkNorm := func(name string) *nn.RMSNorm {
			if t := ts[p+name]; t != nil {
				return norm(t)
			}
			return nil
		}
		if l == 0 {
			m.Config.Hidden = gate.Shape()[1]
		}
		m.Blocks = append(m.Blocks, &LlamaBlock{
			AttnNorm: an,
			Wq:       wq,
			Wk:       wk,
			Wv:       wv,
			Wo:       wo,
			Bq:       bias("self_attn.q_proj.bias"),
			Bk:       bias("self_attn.k_proj.bias"),
			Bv:       bias("self_attn.v_proj.bias"),
			QNorm:    qkNorm("self_attn.q_norm.weight"),
			KNorm:    qkNorm("self_attn.k_norm.weight"),
			FFNNorm:  fn,
			FFN:      &nn.SwiGLU{Wgate: gate, Wup: up, Wdown: down},
		})
	}
	gain, ok := ts["model.norm.weight"]
	if !ok || gain == nil {
		return nil, fmt.Errorf("nlp: HF Llama missing model.norm.weight")
	}
	m.Norm = norm(gain)
	head := tok // tied head if lm_head absent
	if o, ok := ts["lm_head.weight"]; ok {
		head = o
	}
	var err error
	m.Out, err = opts.projection(head, "lm_head.weight")
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (o LlamaHFOptions) projection(t *tensor.Tensor, name string) (*tensor.Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("nlp: HF Llama missing %s", name)
	}
	if t.Ndim() != 2 {
		return nil, fmt.Errorf("nlp: HF Llama %s must be a matrix, got shape %v", name, t.Shape())
	}
	if o.KeepProjectionLayout {
		return t.Cast(o.Dtype).Transpose(0, 1)
	}
	if o.Dtype == tensor.F64 {
		return transpose2D(t), nil
	}
	view, err := t.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	return view.Cast(o.Dtype), nil
}
