package gpu

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/ggufdispatch"
	"github.com/jxsl13/goai/internal/inkling2"
	"github.com/jxsl13/goai/internal/lfm"
	"github.com/jxsl13/goai/nlp"
)

// ModelMemory describes decoder residency and scratch requirements in bytes.
// Weights includes the mapped embedding and optional draft tensors. MetalWeights
// estimates the buffers Metal retains for the target stack at construction.
type ModelMemory struct {
	// Weights includes the checkpoint tensors and resident adapter stacks.
	Weights int64
	// MetalWeights estimates the weight buffers retained at construction.
	MetalWeights int64
	// DiskWeights counts tensors that stay in the checkpoint file. The decoder
	// reads single rows of them. Weights excludes them.
	DiskWeights int64
	// HostExpertBytes counts checkpoint weights placed exclusively on the CPU:
	// MoE experts and router gates, and dense FFN matrices.
	HostExpertBytes int64
	// KVPerToken stores unbounded KV bytes per token for each storage format.
	KVPerToken map[kvStorage]int64
	// StatePerStream is the persistent recurrent state in bytes per sequence.
	StatePerStream int64
	// ScratchPerRow estimates temporary projection memory per prompt row.
	ScratchPerRow int64
	// FixedScratch estimates the workspace allocated at decoder construction.
	FixedScratch int64
	// TrainedContext is the maximum context length declared by the checkpoint.
	TrainedContext int
	// Batchable reports whether the architecture has a batched Metal decoder.
	Batchable bool
	// SupportsQ8KV reports whether the decoder can store its KV cache in Q8.
	SupportsQ8KV bool
	// SupportsPagedQ8KV reports whether the shared paged pool can store Q8
	// pages, see [WithMetalKVQ8].
	SupportsPagedQ8KV bool
	// StreamedMLAWorkspace is the extra Metal recorder storage for the
	// streamed attention and routed expert products in a 2,048-row prefill.
	// Zero means the model layout does not support this path.
	StreamedMLAWorkspace int64
	// MergedExpertRow is the extra storage per prompt row of a pass that
	// merges the experts of several chunks, see [BatchSchedulerConfig].
	// Zero means the model layout does not support this path.
	MergedExpertRow int64
	// HeadScreen is the size of the optional high-bit copy of the output
	// projection, see [WithMetalHeadScreen]. Zero means no support.
	HeadScreen int64
	// Draft describes the optional embedded next-token predictor.
	Draft *DraftMemory

	// Layout supports the optional whole-key score workspace.
	wideMLAPrefill   bool
	reconstructedMLA bool

	architecture    string
	layers          int
	f32KV           bool
	singleHistory   int64
	contiguousLimit int // maximum tokens addressable by a single KV buffer, zero if unrestricted
	logitRowBytes   int64
	routedWeights   []routedDecodeWeights
	routed          expertMemory
	windowKV        []windowKVMemory
}

type windowKVMemory struct {
	maxTokens     int
	bytesPerToken int64
}

// DraftMemory describes the extra decoder activated by an embedded MTP head.
// Its optional KV and scratch are in addition to the target decoder's state.
type DraftMemory struct {
	// KVPerToken stores draft KV bytes per token for each storage format.
	KVPerToken map[kvStorage]int64
	// ScratchPerRow estimates temporary draft workspace per token row.
	ScratchPerRow int64
	// FixedScratch estimates the draft buffers retained at construction.
	FixedScratch int64
	// StatePerStream accounts for the draft’s per-slot verification buffers.
	StatePerStream int64
}

// ProfileGGUF estimates mapped Metal decoder memory before allocation,
// including dense, recurrent, windowed, and mixture-of-experts layouts.
// Pass [WithMetalLoRA] for each adapter, including those initially disabled,
// and [WithMetalControlVector] for steering directions.
// Pool and weight-cache budgets are applied separately by [ModelMemory.PlanMetalMemory].
func ProfileGGUF(raw *gguf.RawFileHandle, options ...MetalBatchOption) (ModelMemory, error) {
	if raw == nil || raw.RawFile == nil {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: missing GGUF for memory profile")
	}
	var config metalBatchConfig
	for _, option := range options {
		option(&config)
	}
	if err := config.validateMLALayout(ggufdispatch.Family(raw)); err != nil {
		return ModelMemory{}, err
	}
	memory, err := profileMetalGGUF(raw, config)
	if err != nil {
		return ModelMemory{}, err
	}
	if err := memory.placeCPUExperts(raw, config.cpuExperts); err != nil {
		return ModelMemory{}, err
	}
	if config.expertSlots != 0 {
		if memory, err = memory.StreamExperts(config.expertSlots); err != nil {
			return ModelMemory{}, err
		}
	}
	if err := memory.placeCPUFFN(raw, config.cpuFFN); err != nil {
		return ModelMemory{}, err
	}
	memory.Batchable = MetalSupportsBatching(memory.architecture) && !memory.f32KV
	if memory.Batchable {
		memory.HeadScreen = headScreenBytes(raw)
	}
	_, q8 := memory.KVPerToken[kvQ8]
	memory.SupportsPagedQ8KV = memory.Batchable && q8 && len(memory.windowKV) == 0
	if len(config.controlVector) > 0 {
		if !memory.Batchable {
			return ModelMemory{}, fmt.Errorf("nlp/gpu: control vectors require a batched Metal decoder")
		}
		shape := raw.Tensors["token_embd.weight"].Shape
		if len(shape) != 2 {
			return ModelMemory{}, fmt.Errorf("nlp/gpu: control vectors require a token embedding matrix")
		}
		for i, dir := range config.controlVector[:min(memory.layers, len(config.controlVector))] {
			active, err := activeControlDirection(i, dir, shape[1])
			if err != nil {
				return ModelMemory{}, err
			}
			if active {
				size := 4 * int64(len(dir))
				memory.Weights += size
				memory.MetalWeights += size
			}
		}
	}
	return memory, nil
}

func profileMetalGGUF(raw *gguf.RawFileHandle, config metalBatchConfig) (ModelMemory, error) {
	arch := ggufdispatch.Family(raw)
	if len(config.lora) > 0 {
		if !MetalSupportsBatching(arch) || arch == "deepseek2" || arch == "qwen35" || arch == "qwen35moe" || arch == "gemma3" || arch == "nemotron" {
			return ModelMemory{}, fmt.Errorf("nlp/gpu: LoRA requires a dense pre-norm SwiGLU decoder, got %s", arch)
		}
	}
	switch arch {
	case "deepseek2":
		model, err := nlp.QuantDeepSeekV2FromMappedGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return deepSeekMetalMemoryProfile(raw, model, !config.reconstructedMLA, kvF16)
	case "gemma3":
		model, c, err := loadGemma3MetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return gemma3MemoryProfile(raw, c)
	case "gpt-oss":
		model, w, err := loadGPTOSSMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return gptossMemoryProfile(raw, w)
	case inkling2.Architecture:
		model, err := inkling2.Load(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		return inklingMemoryProfile(raw, model)
	case "lfm2", "lfm2moe", "lfm3":
		model, err := lfm.Load(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		return liquidMemoryProfile(raw, model)
	case "mixtral":
		return profileMappedMoE(raw, nlp.QuantMixtralFromMappedGGUF)
	case "qwen2moe":
		return profileMappedMoE(raw, nlp.QuantQwen2MoEFromMappedGGUF)
	case "qwen3moe":
		return profileMappedMoE(raw, nlp.QuantQwen3MoEFromMappedGGUF)
	case "nemotron":
		model, err := nlp.QuantNemotronFromMappedGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return nemotronMemoryProfile(raw, model.Config)
	case "nemotron_h", "nemotron_h_moe":
		model, w, err := loadNemotronHMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return nemotronHMemoryProfile(raw, w, nemotronHMetalLayoutFor(w))
	case "spark2_5":
		model, w, err := loadSparkMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return sparkMemoryProfile(raw, w, sparkMetalLayoutFor(w))
	case qwen4Arch:
		if err := config.validateQwen4(); err != nil {
			return ModelMemory{}, err
		}
		model, err := nlp.QuantQwen4FromGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return qwen4MemoryProfile(raw, model)
	case "qwen35", "qwen35moe":
		model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return hybridMemoryProfile(raw, model)
	default:
		model, err := nlp.QuantDenseFromMappedGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return denseMemoryProfile(raw, model, config.lora...)
	}
}

// KVBytes returns the unbounded cache bytes for one token in the selected storage.
func (m ModelMemory) KVBytes(q8 bool) int64 {
	return m.KVPerToken[m.kvFormat(q8)]
}

// RequestKVBytes returns the unbounded cache bytes for one token in the
// storage that req selects.
func (m ModelMemory) RequestKVBytes(req MetalMemoryRequest) int64 {
	return m.KVPerToken[m.requestFormat(req)]
}

func (m ModelMemory) requestFormat(req MetalMemoryRequest) kvStorage {
	if req.Q8 && req.Q4Values {
		return kvQ8Q4
	}
	return m.kvFormat(req.Q8)
}

func (m ModelMemory) kvFormat(q8 bool) kvStorage {
	if q8 {
		return kvQ8
	}
	if m.f32KV {
		return kvF32
	}
	return kvF16
}

func newMemoryProfile(raw *gguf.RawFileHandle, layers int) ModelMemory {
	m := ModelMemory{architecture: ggufdispatch.Family(raw), layers: layers}
	_, separateOutput := raw.Tensors["output.weight"]
	for name, tensor := range raw.Tensors {
		if m.architecture == qwen4Arch && name == qwen4NGramTable {
			m.DiskWeights += int64(len(tensor.Data)) // only the rows of a batch are read
			continue
		}
		m.Weights += int64(len(tensor.Data))
		if name == "token_embd.weight" && separateOutput {
			continue // the host gathers embedding rows from the shared mapping
		}
		if key, ok := strings.CutPrefix(name, "blk."); ok {
			index, _, _ := strings.Cut(key, ".")
			if i, err := strconv.Atoi(index); err == nil && i >= layers {
				continue // optional next-token predictor, allocated when selected
			}
		}
		m.MetalWeights += projectionBackingBytes(raw, name, tensor)
	}
	return m
}

func projectionBackingBytes(raw *gguf.RawFileHandle, name string, value gguf.QuantTensor) int64 {
	if len(value.Shape) >= 2 {
		if pages, _, ok := raw.MappedTensorPages(name); ok {
			return int64(len(pages))
		}
	}
	return int64(len(value.Data))
}

func contextLength(raw *gguf.RawFileHandle, arch string) (int, error) {
	var n int64
	switch v := raw.Metadata[arch+".context_length"].(type) {
	case uint32:
		n = int64(v)
	case uint64:
		n = int64(min(v, math.MaxInt32))
	case int32:
		n = int64(v)
	case int64:
		n = min(v, math.MaxInt32)
	}
	if n <= 0 {
		return 0, fmt.Errorf("nlp/gpu: %s GGUF has no context_length", arch)
	}
	return int(n), nil
}

func memoryKVByStorage(heads, width, layers int, q8 bool) (map[kvStorage]int64, error) {
	if heads < 1 || width < 1 || layers < 0 ||
		int64(heads) > math.MaxInt32/int64(width) {
		return nil, fmt.Errorf("nlp/gpu: invalid KV memory geometry")
	}
	row := int64(heads) * int64(width)
	if int64(layers) > math.MaxInt64/8/row {
		return nil, fmt.Errorf("nlp/gpu: KV memory geometry exceeds addressable memory")
	}
	result := map[kvStorage]int64{
		kvF32: 2 * int64(layers) * kvF32.bytesFor(row),
		kvF16: 2 * int64(layers) * kvF16.bytesFor(row),
	}
	if q8 {
		result[kvQ8] = 2 * int64(layers) * kvQ8.bytesFor(row)
		result[kvQ8Q4] = 2 * int64(layers) * kvQ8Q4.bytesFor(row)
	}
	return result, nil
}

func decoderScratchBytes(dim, q, kv, hidden, experts, shared int, fusedQKV, biasedResidual bool) int64 {
	d := Decoder{
		d: dim, qDim: q, kvDim: kv, hidden: hidden,
		nExperts: experts, moeSharedWidth: shared, moe: experts > 0, residentMoE: experts > 0,
		separateQKVOnly: !fusedQKV,
		qweights:        []qweight{nil}, // quantized projections use residual scratch
	}
	var bytes int64
	d.makeScratch(func(n int) *bufSlot {
		bytes += 4 * int64(n)
		return nil
	}, 1)
	if biasedResidual {
		bytes += 4
	}
	return bytes
}

func denseMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantLlama, adapters ...metalLoRAAdapter) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Blocks))
	m.TrainedContext = c.Ctx
	width, heads := quantHeadDim(model), c.KVHeads
	if heads == 0 {
		heads = c.Heads
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(heads, width, len(model.Blocks), compactKVHead(width))
	m.f32KV = !compactKVHead(width)
	if err != nil || width < 1 || c.Heads < 1 || c.Heads > math.MaxInt32/width {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid dense memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Heads*width, heads*width, c.Hidden, 0, 0, true,
		c.ResidualMult != 0 && c.ResidualMult != 1)
	if len(adapters) > 0 {
		var layout metalLoRA
		if err := layout.buildLayers(adapters, len(model.Blocks), c.Dim, c.Heads*width, heads*width, c.Hidden, nil); err != nil {
			return ModelMemory{}, err
		}
		if layout.weightBytes > math.MaxInt64-max(m.Weights, m.MetalWeights) {
			return ModelMemory{}, fmt.Errorf("nlp/gpu: model and LoRA weights exceed addressable memory")
		}
		m.Weights += layout.weightBytes
		m.MetalWeights += layout.weightBytes
		// One reusable projection and one scale buffer per distinct layout.
		m.ScratchPerRow += 4 * int64(layout.maxR)
		for _, mask := range layout.masks {
			m.ScratchPerRow += 4 * int64(mask.r)
		}
	}
	m.logitRowBytes = 4 * int64(c.Vocab)
	m.FixedScratch = m.ScratchPerRow + m.logitRowBytes + 2*int64(width)
	return m, nil
}

const decoderMemoryReserve = 128 << 20

func (m ModelMemory) stateBytes(slots int) int64 {
	if slots == 1 {
		return m.StatePerStream + m.singleHistory
	}
	return int64(slots) * m.StatePerStream
}

// reserveLogits accounts for the separate multi-row buffer retained
// alongside the resident single row. The Metal bridge takes a signed
// 32-bit byte length for each allocation.
func (m *ModelMemory) reserveLogits(rows int) error {
	if rows <= 1 {
		return nil
	}
	if m.logitRowBytes < 0 || m.logitRowBytes > math.MaxInt32/int64(rows) || m.FixedScratch < 0 ||
		m.FixedScratch > math.MaxInt64-int64(rows)*m.logitRowBytes {
		return fmt.Errorf("nlp/gpu: %s batch logits exceed addressable memory", m.architecture)
	}
	m.FixedScratch += int64(rows) * m.logitRowBytes
	return nil
}

func (m ModelMemory) fixedMetalBytes(slots int) (int64, error) {
	if slots < 1 || m.StatePerStream < 0 || m.singleHistory < 0 ||
		m.StatePerStream > math.MaxInt64/int64(slots) ||
		(slots == 1 && m.singleHistory > math.MaxInt64-m.StatePerStream) {
		return 0, fmt.Errorf("nlp/gpu: invalid %s decoder memory geometry", m.architecture)
	}
	if err := m.reserveLogits(slots); err != nil {
		return 0, err
	}
	reserve := max(decoderMemoryReserve, m.FixedScratch)
	weights := max(m.Weights, m.MetalWeights)
	if weights < 0 || weights > math.MaxInt64-reserve {
		return 0, fmt.Errorf("nlp/gpu: %s weights exceed addressable memory", m.architecture)
	}
	base := weights + reserve
	state := m.stateBytes(slots)
	if state > math.MaxInt64-base {
		return 0, fmt.Errorf("nlp/gpu: %s recurrent state exceeds addressable memory", m.architecture)
	}
	return base + state, nil
}

func (m ModelMemory) fitContext(request, defaultLimit, slots int, storage kvStorage, budget int64, known bool, poolBytes int64) (int, error) {
	if m.TrainedContext <= 0 || request < 0 || request > m.TrainedContext {
		return 0, fmt.Errorf("nlp/gpu: %s cache limit %d outside [0,%d]", m.architecture, request, m.TrainedContext)
	}
	perToken, ok := m.KVPerToken[storage]
	if slots < 1 || !ok || poolBytes < 0 || perToken > math.MaxInt64/int64(slots) ||
		m.StatePerStream > math.MaxInt64/int64(slots) {
		return 0, fmt.Errorf("nlp/gpu: invalid %s decoder memory geometry", m.architecture)
	}
	context := m.TrainedContext
	if m.contiguousLimit > 0 && poolBytes == 0 {
		// Every contiguous slot occupies its own range of the same buffer.
		context = min(context, m.contiguousLimit/slots)
		if max(request, 1) > context {
			return 0, fmt.Errorf("nlp/gpu: %s context %d exceeds the Metal KV buffer limit of %d tokens", m.architecture, request, context)
		}
	}
	if known {
		budget = max(0, budget)
		fixed, err := m.fixedMetalBytes(slots)
		if err != nil {
			return 0, err
		}
		kv := int64(slots) * perToken
		if poolBytes > 0 {
			if fixed > budget || poolBytes > budget-fixed {
				return 0, fmt.Errorf("nlp/gpu: %s KV pool %d exceeds remaining working-set budget %d", m.architecture, poolBytes, budget-fixed)
			}
			fixed += poolBytes
			context = metalKVTableLimit(context, slots, budget-fixed)
			kv = 0
		}
		if fixed > budget {
			context = 0
		} else if len(m.windowKV) != 0 {
			// A local cache stops growing when its ring reaches capacity.
			// Search for the first context that crosses the available budget.
			context = sort.Search(context, func(i int) bool {
				_, ok := m.contextBytes(i+1, slots, kv, budget-fixed)
				return !ok
			})
		} else if kv > 0 {
			context = int(min(int64(context), (budget-fixed)/kv))
		}
		if context == 0 || request > context {
			return 0, fmt.Errorf("nlp/gpu: %s context limit %d exceeds the estimated GPU working-set budget: %d bytes available, %d bytes reserved, KV costs %d bytes/token; largest context that fits is %d tokens",
				m.architecture, request, budget, fixed, kv, context)
		}
	}
	if request > 0 {
		return request, nil
	}
	return min(defaultLimit, context), nil
}

func (m ModelMemory) contextBytes(context, slots int, linearKV, budget int64) (int64, bool) {
	initial := budget
	if linearKV > budget/int64(context) {
		return 0, false
	}
	budget -= linearKV * int64(context)
	for _, window := range m.windowKV {
		rows := int64(min(window.maxTokens, context))
		if rows < 1 || window.bytesPerToken < 0 || window.bytesPerToken > budget/int64(slots)/rows {
			return 0, false
		}
		budget -= window.bytesPerToken * rows * int64(slots)
	}
	return initial - budget, true
}

func decoderMemoryBudget(dev any) (int64, bool) {
	if memory, ok := dev.(backend.MemoryProber); ok {
		return memory.AvailableMemory()
	}
	return 0, false
}

// ProjectedMetalBytes estimates the initial contiguous Metal allocation. It
// excludes lazy prefill scratch, graph temporaries, and optional weight caches.
func (m ModelMemory) ProjectedMetalBytes(context, slots int) int64 {
	total := m.MetalWeights + m.FixedScratch + m.stateBytes(slots) + int64(context)*int64(slots)*m.KVBytes(false)
	for _, window := range m.windowKV {
		total += int64(min(window.maxTokens, context)) * int64(slots) * window.bytesPerToken
	}
	return total
}
