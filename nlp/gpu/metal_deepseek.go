package gpu

import (
	"fmt"
	"math"
	"slices"
	"strconv"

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
	return newQuantDeepSeekV2MetalFromGGUF(raw, contextLimit, false, kvF32, 1, metalBatchConfig{})
}

// NewQuantDeepSeekV2LatentMetalFromGGUF serves a quantized DeepSeek-V2
// checkpoint with a shared float32 latent KV cache. It absorbs the key
// and value weights into the attention projections. A context limit of
// zero uses the model's declared context. Keep raw open until Decoder.Release.
func NewQuantDeepSeekV2LatentMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	return newQuantDeepSeekV2MetalFromGGUF(raw, contextLimit, true, kvF32, 1, metalBatchConfig{})
}

// NewQuantDeepSeekV2F16LatentMetalFromGGUF serves DeepSeek-V2 with a shared
// binary16 latent KV cache and float32 attention accumulation. A context
// limit of zero uses the model's declared context. Keep raw open until Decoder.Release.
func NewQuantDeepSeekV2F16LatentMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	return newQuantDeepSeekV2MetalFromGGUF(raw, contextLimit, true, kvF16, 1, metalBatchConfig{})
}

func newQuantDeepSeekV2MetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int, compact bool, storage kvStorage, slots int, pool metalBatchConfig) (*Decoder, error) {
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
	memory, err := deepSeekMetalMemoryProfile(raw, model, compact, storage)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	var layout metalKVLayout
	if pool.usesPagedKV() {
		layout, err = pool.poolLayoutBytes(memory.KVPerToken[kvF16] * metalKVPageTokens)
		if err != nil {
			return nil, err
		}
		layout.latent = true
	}
	if _, err := memory.fitContext(model.Config.Ctx, model.Config.Ctx, slots, storage, budget, known, layout.reserved); err != nil {
		return nil, err
	}
	ops := newMetalDecoderOps(dev)
	if storage == kvF16 {
		ctx := model.Config.Ctx
		ops.kvStorage = kvF16
		ops.newKVBuffer = func(n int) (buffer, error) {
			if layout.seed > 0 {
				return layout.newBuffer(dev, layout.seed*metalKVPageTokens*(n/ctx))
			}
			if !compact {
				// Reconstructed slots own separate K and V matrices.
				return dev.NewDecodeF16KVBuffer(n)
			}
			if n < 1 || n > math.MaxInt32/slots {
				return nil, fmt.Errorf("nlp/gpu: DeepSeek KV cache exceeds Metal buffer limits")
			}
			return dev.NewDecodeF16KVBuffer(slots * n)
		}
	}
	if err := configureMappedMetalMoE(&ops, dev, raw); err != nil {
		return nil, err
	}
	d, err := newQuantDeepSeekV2Metal(model, ops, compact)
	if err != nil {
		return nil, err
	}
	// A direct decoder has no serving plan. Reserve the complete KV capacity
	// and typical prefill scratch before considering extra score storage.
	if device, ok := dev.(interface{ SupportsWideMLAPrefill() bool }); ok && device.SupportsWideMLAPrefill() && storage == kvF16 {
		d.mlaTileReconstructed = !compact && d.d == 2048 && d.h == 16 && d.kvLoRA == 512 && d.qkNope == 128 && d.qkRope == 64 && d.vHead == 128
		d.mlaStreamPrefill = memory.wideMLAPrefill && memory.StreamedMLAWorkspace > 0
		if memory.wideMLAPrefill && known && d.ops.newZeroBuffer != nil {
			memory.Batchable = true
			capacity := MetalMemoryCapacity{Context: model.Config.Ctx, PoolBytes: layout.reserved}
			request := MetalMemoryRequest{Budget: budget, Slots: slots, ScratchRows: min(model.Config.Ctx, 512), Paged: pool.usesPagedKV()}
			d.mlaScoreBytes = memory.MLAPrefillWorkspace(request, capacity)
		}
	}
	d.metalKVLayout = layout
	if model.TokEmb == nil {
		embedding := raw.Tensors["token_embd.weight"]
		d.mappedEmbed = embedding
	}
	return d, nil
}

func newQuantDeepSeekV2Metal(model *nlp.QuantDeepSeekV2, ops backendOps, compact bool) (*Decoder, error) {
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
	d.mlaCompact = compact
	if compact {
		d.setLatentDimensions()
	}
	d.kvStorage = ops.kvStorage
	mk := d.mkBuf(&err)
	kv := d.mkKVBuf(mk, &err)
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
		gb := d.newMLABlock(mk, kv, b.InputNorm, b.PostAttnNorm, b.KvANorm)
		gb.wkvA, gb.wo = upload(b.WkvA), upload(b.Wo)
		if compact {
			if err == nil {
				var key, value []float32
				key, value, err = packedDeepSeekLatentWeights(cfg, b)
				if err == nil {
					gb.mlaKeyWeights, gb.mlaValueWeights = mk(key).b, mk(value).b
				}
			}
		} else if b.WkvB != nil {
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

// Pack the absorbed weights with output columns contiguous so the Metal
// projection kernels can load adjacent columns across SIMD lanes.
func packedDeepSeekLatentWeights(cfg nlp.DeepSeekV2Config, b *nlp.QuantDeepSeekV2Block) (key, value []float32, err error) {
	rank, nope, width := cfg.KVLoraRank, cfg.QKNope, cfg.VHead
	if rank <= 0 || nope <= 0 || width <= 0 || cfg.Heads <= 0 || nope > math.MaxInt-width ||
		cfg.Heads > math.MaxInt/rank/(nope+width) {
		return nil, nil, fmt.Errorf("invalid latent projection geometry")
	}
	key = make([]float32, cfg.Heads*nope*rank)
	value = make([]float32, cfg.Heads*rank*width)
	if b.WkvB != nil {
		if b.WkvB.In != rank || b.WkvB.Out != cfg.Heads*(nope+width) {
			return nil, nil, fmt.Errorf("invalid fused KV projection geometry")
		}
		weights, err := gguf.Dequantize(b.WkvB.Weight, b.WkvB.QT, b.WkvB.In*b.WkvB.Out)
		if err != nil {
			return nil, nil, err
		}
		raw := weights.Storage().F32()
		for head := range cfg.Heads {
			src := raw[head*(nope+width)*rank:]
			copy(key[head*nope*rank:][:nope*rank], src[:nope*rank])
			for col := range width {
				for i, weight := range src[(nope+col)*rank:][:rank] {
					value[(head*rank+i)*width+col] = weight
				}
			}
		}
		return key, value, nil
	}
	if len(b.KB) != cfg.Heads || len(b.VB) != cfg.Heads {
		return nil, nil, fmt.Errorf("invalid split KV projection geometry")
	}
	for head := range cfg.Heads {
		k, v := b.KB[head], b.VB[head]
		if k == nil || v == nil || k.In != nope || k.Out != rank || v.In != rank || v.Out != width {
			return nil, nil, fmt.Errorf("invalid split KV projection at head %d", head)
		}
		keys, err := gguf.Dequantize(k.Weight, k.QT, rank*nope)
		if err != nil {
			return nil, nil, err
		}
		values, err := gguf.Dequantize(v.Weight, v.QT, rank*width)
		if err != nil {
			return nil, nil, err
		}
		for row := range rank {
			for col, weight := range keys.Storage().F32()[row*nope:][:nope] {
				key[(head*nope+col)*rank+row] = weight
			}
			for col := range width {
				value[(head*rank+row)*width+col] = values.Storage().F32()[col*rank+row]
			}
		}
	}
	return key, value, nil
}

func deepSeekMetalMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantDeepSeekV2, compact bool, storage kvStorage) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Blocks))
	m.reconstructedMLA = !compact
	m.wideMLAPrefill = compact && c.Heads == 16 && c.KVLoraRank == 512 && c.QKRope == 64
	m.TrainedContext = c.Ctx
	if c.Dim < 1 || c.Heads < 1 || c.KVLoraRank < 1 || c.QKNope < 1 || c.QKRope < 1 || c.VHead < 1 {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid DeepSeek-V2 memory geometry")
	}
	cacheValues := int64(c.Heads) * (int64(c.QKNope) + int64(c.QKRope) + int64(c.VHead))
	if compact {
		cacheValues = int64(c.KVLoraRank) + int64(c.QKRope)
	}
	if cacheValues > math.MaxInt64/4/int64(max(1, len(model.Blocks))) {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: DeepSeek-V2 KV memory exceeds addressable size")
	}
	cacheValues *= int64(len(model.Blocks))
	m.KVPerToken = map[kvStorage]int64{kvF32: 4 * cacheValues, kvF16: 2 * cacheValues}
	m.f32KV = storage == kvF32
	hidden, shared, experts := max(c.FFN, c.MoEHidden), 0, 0
	for i, layer := range model.Blocks {
		if compact || layer.WkvB == nil {
			// The decoder uploads absorbed or reconstructed KV projections
			// in Float32 in place of the corresponding quantized file tensors.
			prefix := "blk." + strconv.Itoa(i) + ".attn_"
			for _, suffix := range []string{"kv_b.weight", "k_b.weight", "v_b.weight"} {
				name := prefix + suffix
				if weight, ok := raw.Tensors[name]; ok {
					m.MetalWeights -= projectionBackingBytes(raw, name, weight)
				}
			}
			m.MetalWeights += 4 * int64(c.Heads) * int64(c.KVLoraRank) * (int64(c.QKNope) + int64(c.VHead))
		}
		if layer.Dense != nil {
			hidden = max(hidden, layer.Dense.Gate.Out)
		}
		if layer.MoE != nil {
			experts = max(experts, len(layer.MoE.Experts))
			if layer.MoE.Shared != nil {
				shared = max(shared, layer.MoE.Shared.Gate.Out)
			}
		}
	}
	if m.wideMLAPrefill && storage == kvF16 && c.QKNope == 128 && c.VHead == 128 {
		// mtl_mla_stream_prefill stores 512 reconstructed K/V rows and
		// one F32 peak and mass for every query/head pair.
		const rows = 2048
		m.StreamedMLAWorkspace = 512*int64(c.Heads*(c.QKNope+c.QKRope+c.VHead))*2 +
			rows*int64(c.Heads)*2*4
		if experts > 0 {
			// mtl_recorder_moe_add stores the hidden and down products
			// for every route, four route arrays, and 32-row tile headers.
			// These buffers share the command with the attention scratch.
			routes := int64(rows) * int64(c.TopK)
			headers := (routes/32 + int64(experts)) * 3 * 4
			m.StreamedMLAWorkspace += routes*4*(int64(c.MoEHidden)+int64(c.Dim)+4) +
				((headers + 255) &^ 255) + 7*4
		}
	}
	d := Decoder{
		d: c.Dim, h: c.Heads, qDim: c.Dim, kvDim: c.Dim, hidden: max(hidden, shared),
		mla: true, mlaCompact: compact, qLoRA: c.QLoraRank, kvLoRA: c.KVLoraRank,
		qkNope: c.QKNope, qkRope: c.QKRope, qkHead: c.QKNope + c.QKRope, vHead: c.VHead,
		moe: experts > 0, residentMoE: experts > 0, nExperts: experts, moeSharedWidth: shared,
		qweights: []qweight{nil},
	}
	if compact {
		d.setLatentDimensions()
	}
	d.makeScratch(func(n int) *bufSlot {
		m.ScratchPerRow += 4 * int64(n)
		return nil
	}, 1)
	if m.reconstructedMLA && experts > 0 && storage == kvF16 {
		// The grouped expert recorder retains its intermediate activation,
		// down product, routing arrays and tile headers for this command.
		m.ScratchPerRow += int64(c.TopK) * 4 * (int64(c.MoEHidden) + int64(c.Dim) + 4 + 3)
	}
	m.FixedScratch = m.ScratchPerRow + 4*int64(c.Vocab) + 2*int64(c.QKRope+c.Dim/c.Heads)
	m.logitRowBytes = 4 * int64(c.Vocab)
	if compact {
		// One contiguous layer window is shared by every batched sequence.
		m.FixedScratch += 2*(int64(c.Ctx)+2*mlaTailRows)*int64(d.kvDim) + 4*mlaTailRows*int64(d.h)*int64(d.kvDim+d.kvLoRA)
	}
	return m, nil
}

// The medium-context recorder widens a tile only when it can at least
// double the ordinary query count or fit the complete target tile.
func fitsMLAScoreTile(rows, keys int, budget int64) bool {
	if rows <= 8 || keys < mlaMinWideKeys || keys > mlaMaxWideKeys {
		return false
	}
	rowBytes := int64(keys) * mlaScoreBytesPerQueryKey
	required := mlaMinWideQueries
	if keys < mlaLongWideKeys {
		ordinary := int(mlaOrdinaryScoreBytes / rowBytes)
		if rows <= ordinary {
			return false
		}
		required = min(rows, mlaMaxWideQueries, 2*ordinary)
	}
	return int64(required)*rowBytes <= budget
}

func (d *Decoder) attendMLALatents(mla mlaLatentRecorder, cache buffer, rows, keys int) error {
	var scores buffer
	if !d.fastCachedAttention && fitsMLAScoreTile(rows, keys, d.mlaScoreBytes) {
		if d.mlaScores == nil {
			b, err := d.ops.newZeroBuffer(int(d.mlaScoreBytes / 4))
			if err != nil {
				// Under new memory pressure, use ordinary bounded prefill.
				d.mlaScoreBytes = 0
			} else {
				d.mlaScores = b
			}
		}
		scores = d.mlaScores
	}
	return mla.AttendMLALatentsWithOptions(d.mlaLatentQ.b, cache, d.mlaLatentOut.b, rows, keys, d.h, d.kvLoRA, d.qkRope, d.mlaScale, d.fastCachedAttention, scores)
}

// The serving planner can further restrict a newly constructed decoder
// before warmup. Its budget also accounts for draft and weight-cache space.
func (b *batchedMetalDecoder) LimitMLAPrefillWorkspace(bytes int64) {
	b.model.mlaScoreBytes = min(b.model.mlaScoreBytes, max(0, bytes))
}

func (s *singleDecoder) LimitMLAPrefillWorkspace(bytes int64) {
	s.dec.mlaScoreBytes = min(s.dec.mlaScoreBytes, max(0, bytes))
}
