package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// NewQuantDeepSeekV2MetalFromGGUF serves a quantized DeepSeek-V2 checkpoint
// with mapped expert banks and indexed GPU routing. The reconstructed KV
// cache uses float32. A context limit of zero uses the model's declared
// context. Keep raw open until Decoder.Release.
func NewQuantDeepSeekV2MetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	model, err := nlp.QuantDeepSeekV2FromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if contextLimit < 0 || contextLimit > model.Config.Ctx {
		return nil, fmt.Errorf("nlp/gpu: DeepSeek-V2 cache limit %d outside [0,%d]", contextLimit, model.Config.Ctx)
	}
	if contextLimit > 0 {
		model.Config.Ctx = contextLimit
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	if memory, ok := dev.(backend.MemoryProber); ok {
		if free, known := memory.AvailableMemory(); known {
			cfg := model.Config
			rowBytes := int64(cfg.Heads) * (int64(cfg.QKNope) + int64(cfg.QKRope) + int64(cfg.VHead)) * 4
			if rowBytes > 0 && len(model.Blocks) > 0 && int64(cfg.Ctx) > free/int64(len(model.Blocks))/rowBytes {
				return nil, fmt.Errorf("nlp/gpu: DeepSeek-V2 context %d exceeds the available Metal memory for the reconstructed KV cache", cfg.Ctx)
			}
		}
	}
	ops := newMetalDecoderOps(dev)
	if err := configureMappedMetalMoE(&ops, dev, raw); err != nil {
		return nil, err
	}
	d, err := newQuantDeepSeekV2Metal(model, ops)
	if err != nil {
		return nil, err
	}
	if model.TokEmb == nil {
		embedding := raw.Tensors["token_embd.weight"]
		d.mappedEmbed = &embedding
	}
	return d, nil
}

func newQuantDeepSeekV2Metal(model *nlp.QuantDeepSeekV2, ops backendOps) (*Decoder, error) {
	cfg := model.Config
	hidden := max(cfg.FFN, cfg.MoEHidden)
	nExperts, topK := 0, 0
	for i, b := range model.Blocks {
		if b.Dense != nil {
			hidden = max(hidden, b.Dense.Gate.Out)
		}
		if b.MoE != nil {
			if len(b.MoE.Experts) != cfg.NRoutedExperts || b.MoE.TopK != cfg.TopK ||
				cfg.TopK < 1 || cfg.TopK > cfg.NRoutedExperts ||
				!slices.Equal(b.MoE.Router.Shape(), []int{cfg.Dim, cfg.NRoutedExperts}) {
				return nil, fmt.Errorf("nlp/gpu: inconsistent DeepSeek-V2 expert geometry at layer %d", i)
			}
			nExperts, topK = cfg.NRoutedExperts, cfg.TopK
			if b.MoE.Shared != nil {
				hidden = max(hidden, b.MoE.Shared.Gate.Out)
			}
		}
	}

	d, err := newDeepSeekV2Common(cfg, model.TokEmb, hidden, nExperts, topK, ops)
	if err != nil {
		return nil, err
	}
	mk := d.mkBuf(&err)
	upload := func(q *nn.QuantLinear) linear {
		if err != nil {
			return quantLinear{}
		}
		weight, uploadErr := ops.uploadQWeight(q.Weight, uint32(q.QT), q.Out, q.In)
		if uploadErr != nil {
			err = uploadErr
			return quantLinear{}
		}
		d.qweights = append(d.qweights, weight)
		return quantLinear{w: weight}
	}
	dense := d.f32Lin(mk)
	//perfscan:ignore PS3032 one-time model upload
	for i, b := range model.Blocks {
		gb := d.newMLABlock(mk, b.InputNorm, b.PostAttnNorm, b.KvANorm)
		gb.wkvA, gb.wo = upload(b.WkvA), upload(b.Wo)
		if b.WkvB != nil {
			gb.wkvB = upload(b.WkvB)
		} else if err == nil {
			var reconstructed *tensor.Tensor
			reconstructed, err = reconstructDeepSeekKVProjection(cfg, b)
			if err == nil {
				gb.wkvB = dense(reconstructed)
			}
		}
		if b.Wq != nil {
			gb.wq = upload(b.Wq)
		} else {
			gb.wqA, gb.wqB = upload(b.WqA), upload(b.WqB)
			gb.gQA = mk(flat1D(b.QANorm.Gamma)).b
		}
		if b.Dense != nil {
			gb.wG, gb.wU, gb.wD = upload(b.Dense.Gate), upload(b.Dense.Up), upload(b.Dense.Down)
		} else if err == nil {
			expert := b.MoE.Experts[0]
			gb.moeBank, err = d.uploadQuantExpertBank(i, b.MoE.Experts, expert.Gate.Out, expert.Gate.QT, expert.Down.QT)
			if err == nil {
				d.qweights = append(d.qweights, gb.moeBank)
				d.residentMoE = true
				gb.moeRouter = dense(b.MoE.Router)
			}
			if shared := b.MoE.Shared; shared != nil {
				gb.moeShared = moeFFN{wG: upload(shared.Gate), wU: upload(shared.Up), wD: upload(shared.Down)}
				gb.moeSharedWidth = shared.Gate.Out
				d.moeSharedWidth = max(d.moeSharedWidth, gb.moeSharedWidth)
			}
		}
		if err != nil {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu: DeepSeek-V2 layer %d: %w", i, err)
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(model.Norm.Gamma))
	var mapped qweight
	if ops.mapOutputWeight != nil && err == nil {
		mapped, _ = ops.mapOutputWeight()
	}
	if mapped == nil {
		d.out = upload(model.Out)
	} else {
		d.qweights = append(d.qweights, mapped)
		d.out = quantLinear{w: mapped}
	}
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// The split GGUF form stores absorbed K by head and V in output-row order.
// Expand only this projection for the reconstructed device KV path.
func reconstructDeepSeekKVProjection(cfg nlp.DeepSeekV2Config, b *nlp.QuantDeepSeekV2Block) (*tensor.Tensor, error) {
	rank, nope, value := cfg.KVLoraRank, cfg.QKNope, cfg.VHead
	if len(b.KB) != cfg.Heads || len(b.VB) != cfg.Heads ||
		nope > math.MaxInt-value || cfg.Heads > math.MaxInt/(nope+value)/rank {
		return nil, fmt.Errorf("invalid split KV projection geometry")
	}
	headWidth := nope + value
	width := cfg.Heads * headWidth
	weight := tensor.New(tensor.F32, tensor.Shape{rank, width})
	dst := weight.Storage().F32()
	for head := range cfg.Heads {
		key, val := b.KB[head], b.VB[head]
		if key == nil || val == nil || key.In != nope || key.Out != rank || val.In != rank || val.Out != value {
			return nil, fmt.Errorf("invalid split KV projection at head %d", head)
		}
		k, err := gguf.Dequantize(key.Weight, key.QT, rank*nope)
		if err != nil {
			return nil, err
		}
		v, err := gguf.Dequantize(val.Weight, val.QT, rank*value)
		if err != nil {
			return nil, err
		}
		ks, vs := k.Storage().F32(), v.Storage().F32()
		for row := range rank {
			block := dst[row*width+head*headWidth:][:headWidth]
			copy(block[:nope], ks[row*nope:][:nope])
			for col := range value {
				block[nope+col] = vs[col*rank+row]
			}
		}
	}
	return weight, nil
}
