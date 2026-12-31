package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func nemotronMemoryProfile(raw *gguf.RawFileHandle, c nlp.NemotronConfig) (ModelMemory, error) {
	m := newMemoryProfile(raw, c.Layers)
	m.TrainedContext = c.Ctx
	m.f32KV = !compactKVHead(c.HeadDim)
	if m.f32KV && c.HeadDim > maxF32AttentionHead {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: unsupported Nemotron head width %d", c.HeadDim)
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(c.KVHeads, c.HeadDim, c.Layers, false)
	if err != nil {
		return ModelMemory{}, err
	}
	kv := c.KVHeads * c.HeadDim
	rowBytes := m.kvFormat(false).bytesFor(int64(kv))
	if rowBytes > math.MaxInt32 {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: Nemotron KV row exceeds Metal buffer limit")
	}
	m.contiguousLimit = int(math.MaxInt32 / rowBytes)
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Dim, kv, c.Hidden, 0, 0, false, false)
	m.logitRowBytes = 4 * int64(c.Vocab)
	m.FixedScratch = m.ScratchPerRow + m.logitRowBytes + 2*int64(c.RotaryDim)
	return m, nil
}

func newNemotronMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	return newNemotronDecoderMetal(raw, limit, 1, metalBatchConfig{})
}

func newNemotronDecoderMetal(raw *gguf.RawFileHandle, limit, slots int, config metalBatchConfig) (*Decoder, error) {
	if config.q8KV || config.cpuPrefill || len(config.cpuFFN) > 0 || len(config.lora) > 0 {
		return nil, fmt.Errorf("nlp/gpu: batched Nemotron requires F16 KV and GPU projections without LoRA")
	}
	model, err := nlp.QuantNemotronFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	cfg := model.Config
	memory, err := nemotronMemoryProfile(raw, cfg)
	if err != nil {
		return nil, err
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	storage := memory.kvFormat(false)
	if storage != kvF16 && (slots > 1 || config.usesPagedKV()) {
		return nil, fmt.Errorf("nlp/gpu: batched Nemotron requires a binary16 KV head width")
	}
	if config.usesPagedKV() {
		paged, ok := dev.(interface{ PagedF16KVAvailable() bool })
		if !ok || !paged.PagedF16KVAvailable() {
			return nil, fmt.Errorf("nlp/gpu: paged Nemotron requires tier-2 Metal argument buffers")
		}
	}
	layout, err := config.poolLayout(cfg.KVHeads, cfg.HeadDim, cfg.Layers)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	cfg.Ctx, err = memory.fitContext(limit, cfg.Ctx, slots, storage, budget, known, layout.reserved)
	if err != nil {
		return nil, err
	}
	kvTokens := cfg.Ctx * slots
	if layout.pages > 0 {
		kvTokens = layout.seed * metalKVPageTokens
	}
	if kvTokens > memory.contiguousLimit {
		return nil, fmt.Errorf("nlp/gpu: Nemotron KV exceeds Metal buffer limit")
	}
	mapper, err := mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	configure, err := config.recorderSetup(dev, slots)
	if err != nil {
		return nil, err
	}
	pool := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, func(concurrent bool) (recorder, error) { return configure(pool(concurrent)) })
	if err := setMetalKVStorage(&ops, dev, storage); err != nil {
		return nil, err
	}
	d, err := nemotronDecoderCore(cfg, nil, ops)
	if err != nil {
		return nil, err
	}
	d.metalKVLayout = layout
	d.mappedEmbed = raw.Tensors["token_embd.weight"]
	d.kvStorage, d.separateQKVOnly = storage, true
	mk := d.mkBuf(&err)
	cache := d.mkKVBuf(mk, &err)
	upload := d.loadMappedProjection(mapper, &err)
	for _, b := range model.Blocks {
		d.blocks = append(d.blocks, block{
			wq: upload(b.Wq), wk: upload(b.Wk), wv: upload(b.Wv), wo: upload(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			gFFN: mk(flat1D(b.PostAttnNorm.Gamma)).b, bFFN: mk(flat1D(b.PostAttnNorm.Beta)).b,
			wG: upload(b.Wup), wD: upload(b.Wdown),
			kC: cache(kvTokens * d.kvDim), vC: cache(kvTokens * d.kvDim),
		})
		if err != nil {
			d.Release()
			return nil, err
		}
	}
	d.gFinal = mk(flat1D(model.Norm.Gamma))
	d.bFinal = mk(flat1D(model.Norm.Beta))
	d.out = upload(model.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}
