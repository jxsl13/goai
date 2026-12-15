package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
)

// GraphLlamaDecoder runs Llama-family Q4_K projections with CUDA graph replay.
type GraphLlamaDecoder struct {
	engine        gpudecode.LlamaGraph
	vocab, maxLen int
}

// NewLlamaQ4KGraphCUDA creates a Q4_K graph decoder with an F32 KV cache.
func NewLlamaQ4KGraphCUDA(m *nlp.Llama, maxLen int) (*GraphLlamaDecoder, error) {
	return newLlamaQ4KGraphCUDA(m, maxLen, false)
}

// NewLlamaQ4KGraphCUDAF16 creates a Q4_K graph decoder with an F16 KV cache.
func NewLlamaQ4KGraphCUDAF16(m *nlp.Llama, maxLen int) (*GraphLlamaDecoder, error) {
	return newLlamaQ4KGraphCUDA(m, maxLen, true)
}

func newLlamaQ4KGraphCUDA(m *nlp.Llama, maxLen int, f16KV bool) (*GraphLlamaDecoder, error) {
	device, _ := backend.Get(backend.CUDA)
	provider, ok := device.(gpudecode.LlamaGraphProvider)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: CUDA graph decoder unavailable")
	}
	model, err := cudaLlamaWeights(m)
	if err != nil {
		return nil, err
	}
	if maxLen <= 0 || maxLen > model.Ctx {
		maxLen = model.Ctx
	}
	engine, err := provider.NewQ4KLlamaGraph(model, maxLen, f16KV)
	if err != nil {
		return nil, err
	}
	return &GraphLlamaDecoder{engine: engine, vocab: model.Vocab, maxLen: maxLen}, nil
}

func cudaLlamaWeights(m *nlp.Llama) (gpudecode.LlamaWeights, error) {
	if m == nil || m.Norm == nil {
		return gpudecode.LlamaWeights{}, fmt.Errorf("nlp/gpu: missing Llama model or final norm")
	}
	c := m.Config
	if c.RopeScale != 0 || c.YaRN != nil {
		return gpudecode.LlamaWeights{}, fmt.Errorf("nlp/gpu: the CUDA Llama graph has no rotary scaling")
	}
	model := gpudecode.LlamaWeights{
		Vocab: c.Vocab, Ctx: c.Ctx, Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, Hidden: c.Hidden,
		Eps: c.Eps, RopeBase: c.RopeBase, TokEmb: m.TokEmb, Norm: m.Norm.Gamma, Out: m.Out,
		Blocks: make([]gpudecode.LlamaBlockWeights, len(m.Blocks)),
	}
	for i, b := range m.Blocks {
		if b == nil || b.AttnNorm == nil || b.FFNNorm == nil || b.FFN == nil {
			return gpudecode.LlamaWeights{}, fmt.Errorf("nlp/gpu: incomplete Llama block %d", i)
		}
		model.Blocks[i] = gpudecode.LlamaBlockWeights{
			AttnNorm: b.AttnNorm.Gamma, FFNNorm: b.FFNNorm.Gamma,
			Wq: b.Wq, Wk: b.Wk, Wv: b.Wv, Wo: b.Wo,
			Gate: b.FFN.Wgate, Up: b.FFN.Wup, Down: b.FFN.Wdown,
		}
	}
	return model, nil
}

// startGeneration validates the common bounds and prepares only the work
// needed for the requested tokens. Prefill alone supplies the first token.
func (gd *GraphLlamaDecoder) startGeneration(prompt []int, maxNew int) ([]float32, int, error) {
	if len(prompt) == 0 {
		return nil, 0, fmt.Errorf("nlp/gpu: graph generation needs a non-empty prompt")
	}
	if len(prompt) >= gd.maxLen {
		return nil, 0, fmt.Errorf("nlp/gpu: prompt (%d) >= maxLen (%d)", len(prompt), gd.maxLen)
	}
	steps := min(maxNew, gd.maxLen-len(prompt))
	if steps <= 0 {
		return nil, 0, nil
	}
	logits, err := gd.engine.Prefill(prompt)
	if err != nil {
		return nil, 0, err
	}
	return logits, steps, nil
}

// Generate appends up to maxNew sampled tokens to prompt. After prefill,
// generation replays the captured graph and reads only the logits the sampler needs.
func (gd *GraphLlamaDecoder) Generate(prompt []int, maxNew int, s nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	logits, steps, err := gd.startGeneration(prompt, maxNew)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), prompt...)
	control := generation.Resolve(opts)
	if steps == 0 {
		return out, nil
	}
	// On-device top-k sampling fast-path (§topk): for a penalty-free TopK sampler the whole-vocab D2H +
	// CPU sort per token collapses to a GPU TopK(K) (K·8 bytes out) + a CPU draw over K candidates —
	// bit-identical to the full-vocab sampler (K⊇top-k; candidates fed in vocab-index order so the draw
	// order and rng match). sp==nil ⟹ the flexible CPU-sampler fallback (full ToHost).
	sp, fastK := fastTopKSampler(s, gd.vocab)
	spP, fastC := fastTopPSampler(s, gd.vocab) // pure-top-p device path (mutually exclusive with sp: it needs top-k off)
	fast := sp != nil || spP != nil            // either device fast-path avoids the whole-vocab D2H + host sort per token
	var hostLogits []float32
	buf := make([]float64, gd.vocab)
	for i := range steps {
		pos := len(prompt) + i
		var next int
		if fast && logits == nil { // decode step, logits device-resident — sample on-device
			logitBuffer := gd.engine.DeviceLogits()
			var resolved bool
			if sp != nil { // top-k (± post-shrink top-p/min-p): draw over the K-candidate superset
				gi, gv, e := logitBuffer.TopK(fastK)
				if e != nil {
					return nil, e
				}
				if completeTopK(sp, gv, gd.vocab) {
					next = sampleTopKCandidates(sp, gi, gv)
					resolved = true
				}
			} else { // pure top-p: resolve the nucleus over the top-C candidates using full-vocab stats
				maxL, zexp, e2 := logitBuffer.SoftmaxStatsN(gd.vocab, spP.Temperature)
				if e2 != nil {
					return nil, e2
				}
				// Cheap overflow guard (stats only, no TopK): every prob ≤ the max's 1/Zexp, so the top-C mass
				// ≤ C/Zexp. When that upper bound is below TopP the nucleus provably exceeds C candidates, so
				// skip the O(n·C) device TopK and fall straight to the host path — this keeps flat/high-entropy
				// distributions (huge Zexp) from paying a wasted TopK before the unavoidable full-vocab sort.
				if float64(fastC)/zexp >= spP.TopP {
					gi, gv, e := logitBuffer.TopK(fastC)
					if e != nil {
						return nil, e
					}
					cl := make([]float64, len(gv))
					for i, v := range gv {
						cl[i] = float64(v)
					}
					if tok, ok := spP.SampleTopPFromCandidates(cl, gi, maxL, zexp); ok {
						next = tok
						resolved = true
					}
				}
			}
			if !resolved {
				if hostLogits == nil {
					hostLogits = make([]float32, gd.vocab)
				}
				if err := logitBuffer.DownloadF32(hostLogits); err != nil {
					return nil, err
				}
				logits = hostLogits
			}
		}
		if logits != nil {
			for i, x := range logits {
				buf[i] = float64(x)
			}
			next = s.SampleWithHistory(buf, out)
		}
		out = append(out, next)
		if control.Stop(next, s) || i+1 == steps {
			break
		}
		if i == 0 {
			if err := gd.engine.Capture(); err != nil {
				return nil, err
			}
		}
		if fast {
			if e := gd.engine.Launch(next, pos); e != nil { // no host copy — next iter reads gd.logits
				return nil, e
			}
			logits = nil
		} else {
			l, e := gd.engine.Step(next, pos)
			if e != nil {
				return nil, e
			}
			logits = l
		}
	}
	return out, nil
}

// GenerateGreedy extends prompt by up to maxNew tokens using graph replay and
// device-side argmax. Each decode step transfers only the chosen token.
func (gd *GraphLlamaDecoder) GenerateGreedy(prompt []int, maxNew int, opts ...nlp.GenerateOption) ([]int, error) {
	logits, steps, err := gd.startGeneration(prompt, maxNew)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), prompt...)
	control := generation.Resolve(opts)
	next, best := 0, float32(math.Inf(-1))
	for i, x := range logits {
		if x > best {
			best, next = x, i
		}
	}
	for i := range steps {
		pos := len(prompt) + i
		out = append(out, next)
		if control.Stop(next, nil) || i+1 == steps {
			break
		}
		if i == 0 {
			if err := gd.engine.Capture(); err != nil {
				return nil, err
			}
		}
		if err := gd.engine.Launch(next, pos); err != nil {
			return nil, err
		}
		next = gd.engine.DeviceLogits().Argmax()
	}
	return out, nil
}

// Release frees the graph and its device buffers.
func (gd *GraphLlamaDecoder) Release() {
	if gd != nil && gd.engine != nil {
		gd.engine.Release()
	}
}

// NewBatchedDecoderF16 uploads the model and allocates its paged KV pools.
func NewBatchedDecoderF16(m *nlp.Llama, maxSeqs, maxLen int) (gpudecode.BatchedLlama, error) {
	device, _ := backend.Get(backend.CUDA)
	provider, ok := device.(gpudecode.BatchedLlamaProvider)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: CUDA batched F16 decoder unavailable")
	}
	model, err := cudaLlamaWeights(m)
	if err != nil {
		return nil, err
	}
	return provider.NewBatchedLlamaF16(model, maxSeqs, maxLen)
}
