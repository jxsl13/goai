package gpu

import (
	"container/list"
	"crypto/rand"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
)

const (
	metalKVPageTokens  = 32
	metalKVSeedPages   = 64
	metalKVExtentBytes = 256 << 20
	metalKVPageBits    = 16
)

type metalBatchConfig struct {
	reconstructedMLA    bool
	fastCachedAttention bool
	mlaPrefillRows      int

	slotSimilarity *float32
	slotOnly       bool
	disk           *metalKVDiskConfig
	cpuExperts     map[int]bool
	cpuFFN         map[int]bool
	cpuPrefill     bool
	expertSlots    int
	weightCache    *bool
	pagedBytes     int64
	pagedTokens    int
	q4Values       bool
	q8KV           bool
	headScreen     bool
	lora           []metalLoRAAdapter
	blockIndexDim  int // binary16 indexer channels per token and attention layer
	// controlVector holds one residual-stream direction per layer.
	controlVector [][]float32
}

// MetalBatchOption configures a batched Metal decoder.
type MetalBatchOption func(*metalBatchConfig)

// WithMetalReconstructedMLA stores per-head DeepSeek-V2 keys and values in
// binary16, in a contiguous cache per slot. This trades more memory and
// decode bandwidth for narrower attention products during long prompt prefill.
// Pass the same option to ProfileGGUF to size the context before allocation.
func WithMetalReconstructedMLA() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.reconstructedMLA = true }
}

func (cfg metalBatchConfig) validateMLALayout(family string) error {
	if cfg.reconstructedMLA && (family != "deepseek2" || cfg.q8KV || cfg.usesPagedKV() || cfg.disk != nil) {
		return fmt.Errorf("nlp/gpu: reconstructed MLA requires DeepSeek-V2 with contiguous F16 KV")
	}
	return nil
}

// WithMetalCPUPrefill lets the CPU's matrix units compute a quarter of the
// feed-forward gate and up channels while Metal computes the others. It
// applies to prompt batches of at least 512 rows on M2 Pro, for dense
// Qwen3.5 and Llama-style checkpoints with Q4_K feed-forward weights.
// Other batches compute as before, and opening a decoder on another device
// fails. The CPU rounds its operands
// to binary16 and sums in float32, so logits can differ slightly. Import
// backend/metal for the implementation.
func WithMetalCPUPrefill() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.cpuPrefill = true }
}

// recorderSetup returns the settings that every recorder of a decoder with
// the given number of sequences starts with.
func (cfg metalBatchConfig) recorderSetup(dev gpudecode.MetalFactory, sequences int) (func(recorder, error) (recorder, error), error) {
	var share func(gpudecode.Recorder)
	if cfg.cpuPrefill {
		if f, ok := dev.(interface {
			NewCPUPrefill() func(gpudecode.Recorder)
		}); ok {
			share = f.NewCPUPrefill()
		}
		if share == nil {
			return nil, fmt.Errorf("nlp/gpu: CPU prefill requires an M2 Pro")
		}
	}
	return func(r recorder, err error) (recorder, error) {
		r, err = uncachedMetalRecorder(r, err)
		if err != nil {
			return r, err
		}
		if cfg.cacheWeights(sequences) {
			if cache, ok := r.(interface{ SetBatchWeightCache(bool) }); ok {
				cache.SetBatchWeightCache(true)
			}
		}
		if share != nil {
			share(r)
		}
		return r, nil
	}, nil
}

// WithMetalFastCachedAttention enables the same alternative attention
// reductions as Decoder.SetFastCachedAttention for this batch's lifetime.
func WithMetalFastCachedAttention() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.fastCachedAttention = true }
}

// WithMetalFastCachedAttentionRows enables fast cached attention and allows
// larger physical prefill tiles for a single compact DeepSeek-V2-Lite prompt
// on M2 Pro. A row budget of at least 1,024 or 2,048 permits tiles of that
// size, including a tail one row short of a full tile. Smaller budgets keep
// the ordinary batch tiling. The scheduler limits
// the number of submitted rows. Budget activation memory for the chosen width.
// Different physical batches can change logits and generated text.
// Above 32,768 visible keys, eligible complete wide tiles on M2 Pro can
// use streamed attention through 65,536 keys.
func WithMetalFastCachedAttentionRows(maxRows int) MetalBatchOption {
	return func(cfg *metalBatchConfig) {
		cfg.fastCachedAttention = true
		cfg.mlaPrefillRows = mlaBatchTile(maxRows)
	}
}

// WithMetalSlotPromptSimilarity prefers the idle slot whose common prefix
// covers the largest fraction of the incoming prompt, strictly above threshold.
// The threshold must be in [0,1]. Zero selects the least recently used slot.
// Without this option, the decoder chooses the longest reusable KV prefix.
// Shared pages remain reusable independently of the selected slot.
func WithMetalSlotPromptSimilarity(threshold float32) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.slotSimilarity = &threshold }
}

// WithMetalSlotOnlyCache limits prompt reuse to the KV and recurrent state
// still held by a slot. The decoder takes no extra prompt snapshots and
// releases unreferenced pages immediately. Active requests can still fork
// a common prefix. This option cannot be combined with a disk cache.
func WithMetalSlotOnlyCache() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.slotOnly = true }
}

// WithMetalKVPoolBytes sets the byte budget for paged attention KV. A zero
// budget uses contiguous KV. The paged pool adds storage as sequences append.
func WithMetalKVPoolBytes(bytes int64) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.pagedBytes = bytes }
}

// WithMetalKVPoolTokens sets the total shared KV capacity in tokens. Metal
// rounds the capacity up to an attention page. Zero uses contiguous KV.
func WithMetalKVPoolTokens(tokens int) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.pagedTokens = tokens }
}

// WithMetalKVQ8 stores the paged KV pool as signed bytes with one binary16
// scale per 32 channels, 53.125% of the binary16 pool bytes, so the same
// budget holds 1.88 times the tokens. It needs [WithMetalKVPoolBytes] or
// [WithMetalKVPoolTokens]. Quantization can change logits and generated text.
func WithMetalKVQ8() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.q8KV = true }
}

// WithMetalKVQ8Q4 stores the paged KV pool with the keys of [WithMetalKVQ8]
// and values in four bits: each group of 32 channels spans 15 steps between
// its own minimum and maximum. A page takes 42% of the binary16 bytes, so the
// same budget holds 2.37 times the tokens, 1.26 times those of the Q8 pool.
// It needs [WithMetalKVPoolBytes] or [WithMetalKVPoolTokens] and a model that
// supports Q8 pages. It changes logits several times as much as Q8 does.
func WithMetalKVQ8Q4() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.q8KV, cfg.q4Values = true, true }
}

// WithMetalBatchWeightCache selects whether batched Metal projections may
// retain expanded weights within the active backend cache budget.
func WithMetalBatchWeightCache(enabled bool) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.weightCache = &enabled }
}

func (cfg metalBatchConfig) cacheWeights(slots int) bool {
	if cfg.weightCache != nil {
		return *cfg.weightCache
	}
	return slots >= 64
}

func (cfg metalBatchConfig) usesPagedKV() bool {
	return cfg.pagedBytes > 0 || cfg.pagedTokens > 0
}

type metalKVLayout struct {
	pages, seed, extent int
	reserved            int64
	pageBytes           int64
	// q8 stores each page as signed bytes plus one binary16 scale per 32 channels.
	q8 bool
	// q4Values, only set with q8, stores the values of each page in four bits.
	q4Values bool
	latent   bool // one compressed row per token instead of separate K and V
	index    int  // binary16 channels per token that rank blocks of positions
}

func (cfg metalBatchConfig) poolLayout(kvHeads, headDim, attentionLayers int) (metalKVLayout, error) {
	if !cfg.usesPagedKV() {
		if cfg.q8KV {
			return metalKVLayout{}, fmt.Errorf("nlp/gpu: Q8 Metal KV needs a paged KV pool")
		}
		return metalKVLayout{}, nil
	}
	// Each binary16 channel takes two bytes per token in K and in V. A Q8
	// page takes 34 bytes per channel in each: 32 bytes and one scale.
	pageBytes := int64(metalKVPageTokens) * int64(kvHeads) * int64(headDim) * 4 * int64(attentionLayers)
	if cfg.q8KV {
		pageBytes = metalKVPageBytesQ8 * int64(kvHeads) * int64(headDim) * int64(attentionLayers)
	}
	if cfg.q4Values {
		pageBytes = (metalKVPageBytesQ8/2 + metalKVPageBytesQ4Values) * int64(kvHeads) * int64(headDim) * int64(attentionLayers)
	}
	pageBytes += int64(metalKVPageTokens) * 2 * int64(cfg.blockIndexDim) * int64(attentionLayers)
	layout, err := cfg.poolLayoutBytes(pageBytes)
	layout.index = cfg.blockIndexDim
	return layout, err
}

func (cfg metalBatchConfig) poolLayoutBytes(pageBytes int64) (metalKVLayout, error) {
	pages, reserved, err := metalPoolPages(int64(cfg.pagedTokens), cfg.pagedBytes, pageBytes)
	if err != nil {
		return metalKVLayout{}, err
	}
	extent := metalKVExtentPages(pageBytes)
	seed := min(pages, metalKVSeedPages, extent)
	return metalKVLayout{pages: pages, seed: seed, extent: extent, reserved: reserved, pageBytes: pageBytes, q8: cfg.q8KV, q4Values: cfg.q4Values}, nil
}

// metalKVPageBytesQ8 is the size of one Q8 page per KV channel and layer:
// 32 bytes plus one binary16 scale, in both K and V.
const metalKVPageBytesQ8 = 2 * 34

// metalKVPageBytesQ4Values is the size of one page of four-bit values per
// channel and layer: 16 bytes plus a binary16 step and minimum.
const metalKVPageBytesQ4Values = 16 + 4

// partBytes returns the bytes of one page in a key (part 0) or value slab.
func (layout metalKVLayout) partBytes(kvDim, part int) int {
	switch {
	case layout.q4Values && part == 1:
		return metalKVPageBytesQ4Values * kvDim
	case layout.q8:
		return metalKVPageBytesQ8 / 2 * kvDim
	default:
		return metalKVPageTokens * kvDim * 2
	}
}

// useStorage points a decoder's seed slabs at the layout's page storage.
// Binary16 pools keep the configured allocator.
func (layout metalKVLayout) useStorage(ops *backendOps, dev any) {
	if !layout.q8 {
		return
	}
	ops.kvStorage = kvQ8
	ops.newKVBuffer = func(n int) (gpudecode.Buffer, error) { return layout.newBuffer(dev, n) }
	if layout.q4Values {
		ops.newKVValueBuffer = func(n int) (gpudecode.Buffer, error) { return layout.newValueBuffer(dev, n) }
	}
}

// newValueBuffer allocates n values of a pool's value slab.
func (layout metalKVLayout) newValueBuffer(dev any, n int) (gpudecode.Buffer, error) {
	if !layout.q4Values {
		return layout.newBuffer(dev, n)
	}
	factory, ok := dev.(interface {
		NewDecodePagedQ4ValueBuffer(int) (gpudecode.Buffer, error)
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver has no paged Q4 value allocator")
	}
	return factory.NewDecodePagedQ4ValueBuffer(n)
}

// newBuffer allocates n channels of the layout's page storage, those of the
// keys if the values are stored differently.
func (layout metalKVLayout) newBuffer(dev any, n int) (gpudecode.Buffer, error) {
	if layout.q8 {
		factory, ok := dev.(interface {
			NewDecodePagedQ8KVBuffer(int) (gpudecode.Buffer, error)
		})
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Metal driver has no paged Q8 KV allocator")
		}
		return factory.NewDecodePagedQ8KVBuffer(n)
	}
	factory, ok := dev.(interface {
		NewDecodeF16KVBuffer(int) (gpudecode.Buffer, error)
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver has no binary16 KV allocator")
	}
	return factory.NewDecodeF16KVBuffer(n)
}

func (layout metalKVLayout) parts() int {
	if layout.latent {
		return 1
	}
	return 2
}

func (layout metalKVLayout) shaderPage(id uint32) uint32 {
	if id < uint32(layout.seed) {
		return id
	}
	remaining := id - uint32(layout.seed)
	slab, offset := remaining/uint32(layout.extent)+1, remaining%uint32(layout.extent)
	return slab<<metalKVPageBits | offset
}
func metalKVExtentPages(pageBytes int64) int {
	return int(min(max(1, metalKVExtentBytes/pageBytes), 1<<metalKVPageBits))
}

func metalPoolPages(tokens, bytes, pageBytes int64) (pages int, reserved int64, err error) {
	if pageBytes <= 0 || tokens < 0 || bytes < 0 || (tokens > 0 && bytes > 0) {
		return 0, 0, fmt.Errorf("nlp/gpu: invalid geometry for a shared Metal KV pool")
	}
	count := bytes / pageBytes
	if tokens > 0 {
		count = (tokens-1)/metalKVPageTokens + 1
	}
	if count < 1 || count > math.MaxUint32 || count > math.MaxInt64/pageBytes || count > int64(math.MaxInt) {
		return 0, 0, fmt.Errorf("nlp/gpu: invalid Metal KV pool budget")
	}
	extent := metalKVExtentPages(pageBytes)
	seed := min(int(count), metalKVSeedPages, extent)
	if count-int64(seed) > int64((1<<metalKVPageBits)-1)*int64(extent) {
		return 0, 0, fmt.Errorf("nlp/gpu: Metal KV pool exceeds the slab address space")
	}
	reserved = bytes
	if tokens > 0 {
		reserved = count * pageBytes
	}
	return int(count), reserved, nil
}

type metalPagedKVAppender interface {
	RecordPagedKVF16(k, v, inv, table buffer, slabs []buffer, states []uint32,
		kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error
}

type metalPagedAttention interface {
	RecordPagedAttentionF16KV(q, k, v, inv, out, table buffer, slabs []buffer, states []uint32,
		outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error
}

type metalPagedQ8KVAppender interface {
	RecordPagedKVQ8(k, v, inv, table buffer, slabs []buffer, states []uint32,
		kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error
}

type metalPagedQ8Attention interface {
	RecordPagedAttentionQ8KV(q, k, v, inv, out, table buffer, slabs []buffer, states []uint32,
		outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error
}

type metalPagedQ8Q4KVAppender interface {
	RecordPagedKVQ8Q4(k, v, inv, table buffer, slabs []buffer, states []uint32,
		kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error
}

type metalPagedQ8Q4Attention interface {
	RecordPagedAttentionQ8Q4KV(q, k, v, inv, out, table buffer, slabs []buffer, states []uint32,
		outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error
}

// metalPagedAppend rotates and stores keys and values without attention.
type metalPagedAppend func(k, v, inv, table buffer, slabs []buffer, states []uint32,
	kvHeads, dk, rotaryDim, kvStride, kOff, vOff, tableStride int, posDiv, rotaryGain float32, interleaved bool) error

// metalPagedAttend appends keys and values, then attends over the leading outputRows.
type metalPagedAttend func(q, k, v, inv, out, table buffer, slabs []buffer, states []uint32,
	outputRows, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error

// appender returns r's KV-only append for the pool's page storage.
func (p *metalPagedKV) appender(r recorder) (metalPagedAppend, bool) {
	if p.layout.q4Values {
		if a, ok := r.(metalPagedQ8Q4KVAppender); ok {
			return a.RecordPagedKVQ8Q4, true
		}
		return nil, false
	}
	if p.layout.q8 {
		if a, ok := r.(metalPagedQ8KVAppender); ok {
			return a.RecordPagedKVQ8, true
		}
		return nil, false
	}
	if a, ok := r.(metalPagedKVAppender); ok {
		return a.RecordPagedKVF16, true
	}
	return nil, false
}

// Keep the method-value selection inline so each attention layer can
// call its recorder without allocating a bound method on the heap.
var (
	errNoPagedQ8  = errors.New("nlp/gpu: Metal recorder lacks paged Q8 attention")
	errNoPagedF16 = errors.New("nlp/gpu: Metal recorder lacks paged binary16 attention")
)

// attention returns r's paged attention for the pool's page storage.
func (p *metalPagedKV) attention(r recorder) (metalPagedAttend, error) {
	if p.layout.q4Values {
		if a, ok := r.(metalPagedQ8Q4Attention); ok {
			return a.RecordPagedAttentionQ8Q4KV, nil
		}
		return nil, errNoPagedQ8
	}
	if p.layout.q8 {
		if a, ok := r.(metalPagedQ8Attention); ok {
			return a.RecordPagedAttentionQ8KV, nil
		}
		return nil, errNoPagedQ8
	}
	if a, ok := r.(metalPagedAttention); ok {
		return a.RecordPagedAttentionF16KV, nil
	}
	return nil, errNoPagedF16
}

// All attention layers share physical page IDs. Each layer owns its paired
// K/V slabs, and a slot's table maps logical blocks to physical page IDs.
type metalPagedKV struct {
	layout       metalKVLayout
	stride       int
	pages        [][]uint32
	refs         []int32
	free         []uint32
	pageCache    []*metalCachedPage
	byHash       map[metalKVHash]*metalCachedPage
	byStart      map[metalKVHash][]*metalCachedPage
	idle         list.List
	states       list.List
	rootHash     metalKVHash
	rootBranches [2]*metalCachedPage // short replays, most recently used first
	tailRows     uint32              // bit n hints that a displaced prompt ended n rows into a page
	diskMinPages int                 // zero when persistence is disabled
	queueMatch   []uint32            // scratch for read-only admission estimates
	matched      []uint32
	slabs        [][]buffer
	index        [][]buffer // per layer, one buffer per slab if the layout has an index
	table        buffer
	tableHost    []float32
	ends         []int
	dirty        bool
	alloc        func(n, part int) (buffer, error) // n keys (part 0) or values
	growthPaused func() bool

	// Admission scratch indexed by committed physical page ID.
	admissionSeen []bool
}

func newMetalPagedKV(d *Decoder, slots int, layout metalKVLayout) (*metalPagedKV, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	p := &metalPagedKV{
		layout: layout, stride: metalKVPages(d.maxLen),
		pages: make([][]uint32, slots), slabs: make([][]buffer, len(d.blocks)),
		ends:   make([]int, slots),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.alloc = func(n, part int) (buffer, error) {
		if part == 1 {
			return layout.newValueBuffer(dev, n)
		}
		return layout.newBuffer(dev, n)
	}
	if pressure, ok := dev.(interface{ PagedKVMemoryPressure() bool }); ok {
		p.growthPaused = pressure.PagedKVMemoryPressure
		// Subscribe before the first request can grow the pool.
		p.growthPaused()
	}
	// Each decoder owns one immutable model, adapter and modality namespace.
	rand.Read(p.rootHash[:])
	p.tableHost = make([]float32, slots*p.stride)
	p.table, err = d.ops.scratchBuffer(len(p.tableHost))
	if err != nil {
		return nil, err
	}
	d.all = append(d.all, p.table)
	for i, layer := range d.blocks {
		if layer.dnet == nil {
			p.slabs[i] = []buffer{layer.kC}
			if !layout.latent {
				p.slabs[i] = append(p.slabs[i], layer.vC)
			}
		}
	}
	if layout.index > 0 {
		p.index = make([][]buffer, len(d.blocks))
		for i := range d.blocks {
			if len(p.slabs[i]) == 0 {
				continue
			}
			b, err := metalKVLayout{}.newBuffer(dev, layout.seed*metalKVPageTokens*layout.index)
			if err != nil {
				return nil, err
			}
			d.all = append(d.all, b)
			p.index[i] = []buffer{b}
		}
	}
	p.addPages(layout.seed)
	return p, nil
}

func metalKVPages(tokens int) int {
	if tokens <= 0 {
		return 0
	}
	return (tokens-1)/metalKVPageTokens + 1
}

func metalKVTableLimit(context, slots int, bytes int64) int {
	pages := bytes / 4 / int64(slots)
	if pages >= int64(metalKVPages(context)) {
		return context
	}
	return int(pages) * metalKVPageTokens
}

func (p *metalPagedKV) addPages(n int) {
	start := len(p.refs)
	p.refs = append(p.refs, make([]int32, n)...)
	p.pageCache = append(p.pageCache, make([]*metalCachedPage, n)...)
	for i := n - 1; i >= 0; i-- {
		p.free = append(p.free, uint32(start+i))
	}
}

func (p *metalPagedKV) pressured() bool {
	return p.growthPaused != nil && p.growthPaused()
}

func (p *metalPagedKV) nextExtentPages() int {
	return min(p.layout.extent, p.layout.pages-len(p.refs))
}

func (p *metalPagedKV) grow(d *Decoder) (err error) {
	if p.pressured() {
		return errMetalKVGrowthPaused
	}
	n := p.nextExtentPages()
	size := n * metalKVPageTokens * d.kvDim
	parts := p.layout.parts()
	allocated := make([]buffer, 0, len(p.slabs)*parts)
	defer func() {
		if err != nil {
			for _, b := range allocated {
				b.Release()
			}
		}
	}()
	for _, layer := range p.slabs {
		if len(layer) == 0 {
			continue
		}
		for part := range parts {
			if p.pressured() {
				return errMetalKVGrowthPaused
			}
			buf, err := p.alloc(size, part)
			if err != nil {
				return err
			}
			allocated = append(allocated, buf)
		}
	}
	index := len(allocated)
	for _, layer := range p.index {
		if len(layer) == 0 {
			continue
		}
		if p.pressured() {
			return errMetalKVGrowthPaused
		}
		// The index is binary16 like the pool.
		buf, err := p.alloc(n*metalKVPageTokens*p.layout.index, 0)
		if err != nil {
			return err
		}
		allocated = append(allocated, buf)
	}
	// Pressure can change while the device allocates the last layer buffer.
	// Publish only complete extents allocated without a warning.
	if p.pressured() {
		return errMetalKVGrowthPaused
	}
	at := 0
	for i, layer := range p.slabs {
		if len(layer) != 0 {
			p.slabs[i] = append(layer, allocated[at:at+parts]...)
			at += parts
		}
	}
	for i, layer := range p.index {
		if len(layer) != 0 {
			p.index[i] = append(layer, allocated[index])
			index++
		}
	}
	d.all = append(d.all, allocated...)
	p.addPages(n)
	return nil
}

// pageSpan locates a K or V page. The offset uses the same units as
// part, the size of one page in that slab.
func (p *metalPagedKV) pageSpan(layer int, id uint32, v, part int) (buffer, int) {
	address := p.layout.shaderPage(id)
	slab := int(address >> metalKVPageBits)
	index := int(address & (1<<metalKVPageBits - 1))
	return p.slabs[layer][p.layout.parts()*slab+v], index * part
}

// Dense KV can rewind inside a published page if an idle page
// provides room for a private copy. Recurrent state cannot rewind.
func (b *batchedMetalDecoder) canRecycleTail() bool {
	return b.model.qwen35 == nil && !b.slotOnly && b.paged.idle.Len() > 0
}

func (b *batchedMetalDecoder) copyTail(slot, index int, src uint32) bool {
	p := b.paged
	if len(p.free) == 0 {
		// Copy a protected page in its own slot or attach a missing
		// page. Keep an existing private destination on a peer hit.
		if !b.canRecycleTail() || index < len(p.pages[slot]) && p.pages[slot][index] != src {
			return false
		}
		if len(p.refs) < p.layout.pages {
			if err := b.preparePagedSpace(1); err != nil || len(p.free) == 0 {
				return false
			}
		}
	}
	dst, ok := b.copyBranchPage(src)
	if !ok {
		return false
	}
	b.paged.trim(slot, index)
	b.paged.appendPage(slot, dst)
	return true
}

// A follower that needs a new page would also need one to recompute
// the tail. At capacity, try recycling an idle page before recomputing.
func (b *batchedMetalDecoder) copyPromptPage(slot, index int, src uint32) (uint32, bool) {
	p := b.paged
	if len(p.free) == 0 && len(p.pages[slot]) <= index {
		if len(p.refs) == p.layout.pages {
			return b.copyBranchPage(src)
		}
		// Recomputing the missing rows would grow the pool on the
		// next pass. Reserve the same space before copying instead.
		if b.slotOnly || p.pressured() || b.preparePagedSpace(1) != nil {
			return 0, false
		}
	}
	return b.copyPagedKV(src)
}

// copyPagedKV copies a page into spare storage without growing the pool
// or evicting cached pages. Only remove the destination after success.
func (b *batchedMetalDecoder) copyPagedKV(src uint32) (uint32, bool) {
	p := b.paged
	if len(p.free) == 0 {
		return 0, false
	}
	dst := p.free[len(p.free)-1]
	r, err := b.model.ops.newRecorder()
	if err != nil {
		return 0, false
	}
	defer r.Free()
	if err := b.recordPageCopy(r, src, dst); err != nil {
		return 0, false
	}
	if err := r.Finish(); err != nil {
		return 0, false
	}
	p.free = p.free[:len(p.free)-1]
	return dst, true
}

func (b *batchedMetalDecoder) recordPageCopy(r recorder, src, dst uint32) error {
	p := b.paged
	for layer, slabs := range p.slabs {
		if len(slabs) == 0 {
			continue
		}
		for v := range p.layout.parts() {
			// Blit counts elements: bytes in Q8 slabs, two-byte halves otherwise.
			part := p.layout.partBytes(b.model.kvDim, v)
			if !p.layout.q8 {
				part /= 2
			}
			from, srcOff := p.pageSpan(layer, src, v, part)
			to, dstOff := p.pageSpan(layer, dst, v, part)
			if err := r.Blit(from, srcOff, to, dstOff, part); err != nil {
				return err
			}
		}
	}
	for _, slabs := range p.index {
		if len(slabs) == 0 {
			continue
		}
		page := metalKVPageTokens * p.layout.index
		from, to := p.layout.shaderPage(src), p.layout.shaderPage(dst)
		const low = 1<<metalKVPageBits - 1
		if err := r.Blit(slabs[from>>metalKVPageBits], int(from&low)*page, slabs[to>>metalKVPageBits], int(to&low)*page, page); err != nil {
			return err
		}
	}
	return nil
}

// protectedTail reports whether appending at length would overwrite
// part of a shared or published page. A full page needs no further writes.
func (p *metalPagedKV) protectedTail(slot, length int) bool {
	if length%metalKVPageTokens == 0 {
		return false
	}
	id := p.pages[slot][length/metalKVPageTokens]
	return p.refs[id] > 1 || p.pageCache[id] != nil
}

func (p *metalPagedKV) trim(slot, keep int) {
	// Pages released together have the same age. Queue the tail first
	// so eviction preserves the longest usable prefix of the hash chain.
	for _, id := range slices.Backward(p.pages[slot][keep:]) {
		p.refs[id]--
		if p.refs[id] == 0 {
			if entry := p.pageCache[id]; entry != nil {
				entry.idle = p.idle.PushBack(entry)
			} else {
				p.free = append(p.free, id)
			}
		}
	}
	p.pages[slot] = p.pages[slot][:keep]
}

func (p *metalPagedKV) appendPage(slot int, id uint32) {
	if entry := p.pageCache[id]; entry != nil && entry.idle != nil {
		p.idle.Remove(entry.idle)
		entry.idle = nil
	}
	p.tableHost[slot*p.stride+len(p.pages[slot])] = math.Float32frombits(p.layout.shaderPage(id))
	p.pages[slot] = append(p.pages[slot], id)
	p.refs[id]++
	p.dirty = true
}

func (b *batchedMetalDecoder) cacheBase(seq *metalBatchSequence) uint32 {
	if b.paged != nil || b.reconstructed != nil {
		return uint32(seq.slot)
	}
	return uint32(seq.slot * b.model.maxLen * b.model.kvDim)
}

var errMetalKVPoolExhausted = errors.New("nlp/gpu: paged Metal KV pool exhausted")
var errMetalKVGrowthPaused = fmt.Errorf("%w: growth paused by macOS memory pressure", errMetalKVPoolExhausted)

// Reserve the whole scheduler step before running either prompt evaluation or
// decode, since a pressure retry must not replay already committed tokens.
func (b *batchedMetalDecoder) reserveBatchKV(sequences []gpudecode.BatchSequence, groups [][]int32) error {
	if b.paged == nil {
		return nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.selectSequences(sequences, len(groups)); err != nil {
		return err
	}
	for i, seq := range b.active[:len(groups)] {
		b.paged.ends[i] = seq.length + len(groups[i])
	}
	return b.reservePaged(len(groups))
}

func (b *batchedMetalDecoder) reservePaged(rows int) error {
	p := b.paged
	need := 0
	for i, seq := range b.active[:rows] {
		need += max(0, metalKVPages(p.ends[i])-len(p.pages[seq.slot]))
	}
	if err := b.preparePagedSpace(need); err != nil {
		return err
	}
	for i, seq := range b.active[:rows] {
		for end := metalKVPages(p.ends[i]); len(p.pages[seq.slot]) < end; {
			p.appendPage(seq.slot, b.takePagedPage())
		}
	}
	return nil
}

func (b *batchedMetalDecoder) preparePagedSpace(need int) error {
	p := b.paged
	if need <= len(p.free) {
		return nil
	}
	// With no separate cache budget, do not grow the pool just to
	// preserve idle histories. Active slots still own their references.
	if b.slotOnly {
		for need > len(p.free) {
			if !b.reclaimIdlePagedSlot() {
				break
			}
		}
		if need <= len(p.free) {
			return nil
		}
	}
	var growthErr error
	if p.pressured() {
		growthErr = errMetalKVGrowthPaused
	}
	for {
		growth := 0
		if growthErr == nil {
			growth = p.layout.pages - len(p.refs)
		}
		for need > len(p.free)+p.idle.Len()+growth {
			if !b.reclaimIdlePagedSlot() {
				if errors.Is(growthErr, errMetalKVPoolExhausted) {
					return growthErr
				}
				if growthErr != nil {
					return fmt.Errorf("%w: %w", errMetalKVPoolExhausted, growthErr)
				}
				return errMetalKVPoolExhausted
			}
		}
		if len(p.free) >= need || growth == 0 {
			return nil
		}
		// Return borrowed bytes before allocating even the first layer.
		if b.shareReplayKV {
			next := len(p.refs) + p.nextExtentPages()
			if !b.reclaimReplayBytes(b.replayLimit(next)) {
				growthErr = errMetalKVPoolExhausted
				continue
			}
		}
		// If the device refuses an allocation before the OS delivers its
		// warning, try the same committed-page fallback.
		growthErr = p.grow(b.model)
		if growthErr == nil {
			// Recorded commands bind the current slab addresses. Re-encode
			// before using any page from the newly committed extent.
			b.dropNextDecode()
		}
	}
}

func (b *batchedMetalDecoder) reclaimIdlePagedSlot() bool {
	p := b.paged
	oldest := -1
	for i, seq := range b.slots {
		if seq == nil && len(p.pages[i]) > 0 && (oldest < 0 || b.prefixes[i].used < b.prefixes[oldest].used) {
			oldest = i
		}
	}
	if oldest < 0 {
		return false
	}
	p.trim(oldest, 0)
	b.dropSlotPrefix(oldest)
	return true
}

func (b *batchedMetalDecoder) canForkPromptTail() bool {
	return b.paged != nil
}

// installPrefix shares complete pages. The caller has already
// copied any writable tail. An idle replay can instead reference a
// read-only tail until admission copies it.
func (p *metalPagedKV) installPrefix(slot int, pages []uint32, length int, tail uint32) {
	p.trim(slot, 0)
	for _, id := range pages[:length/metalKVPageTokens] {
		p.appendPage(slot, id)
	}
	if length%metalKVPageTokens != 0 {
		p.appendPage(slot, tail)
	}
}

func (b *batchedMetalDecoder) sharePagedPrefixes(forks []promptPrefixFork) error {
	p := b.paged
	for _, fork := range forks {
		source, ok := fork.source.(*metalBatchSequence)
		target, targetOK := fork.target.(*metalBatchSequence)
		if !ok || !targetOK || source == target || source.decoder != b || target.decoder != b ||
			b.slots[source.slot] != source || b.slots[target.slot] != target ||
			fork.length <= target.length || fork.length > source.length {
			return fmt.Errorf("nlp/gpu: invalid shared Metal KV prefix")
		}
	}
	for i := range forks {
		fork := &forks[i]
		source, target := fork.source.(*metalBatchSequence), fork.target.(*metalBatchSequence)
		full := fork.length / metalKVPageTokens
		var tail uint32
		if fork.length%metalKVPageTokens != 0 {
			var ok bool
			tail, ok = b.copyPromptPage(target.slot, full, p.pages[source.slot][full])
			if !ok {
				fork.length = max(target.length, full*metalKVPageTokens)
				if fork.length == target.length {
					continue
				}
			}
		}
		p.installPrefix(target.slot, p.pages[source.slot], fork.length, tail)
		b.replaceSlotPrefix(target, fork.length)
	}
	return nil
}
