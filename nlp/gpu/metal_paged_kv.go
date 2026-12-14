package gpu

import (
	"container/list"
	"crypto/rand"
	"errors"
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend/gpudecode"
)

const (
	metalKVPageTokens = 32
	metalKVSlabPages  = 64
)

type metalBatchConfig struct {
	weightCache *bool
	pagedBytes  int64
	pagedTokens int
}

// MetalBatchOption configures a batched Metal decoder.
type MetalBatchOption func(*metalBatchConfig)

// WithMetalKVPoolBytes sets the byte budget for paged attention KV. A zero
// budget uses contiguous KV. Paged KV allocates slabs as sequences append.
func WithMetalKVPoolBytes(bytes int64) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.pagedBytes = bytes }
}

// WithMetalKVPoolTokens sets the total shared KV capacity in tokens. Metal
// rounds the capacity up to an attention page. Zero uses contiguous KV.
func WithMetalKVPoolTokens(tokens int) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.pagedTokens = tokens }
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

func (cfg metalBatchConfig) poolPages(kvHeads, headDim, attentionLayers int) (pages int, bytes int64, err error) {
	if !cfg.usesPagedKV() {
		return 0, 0, nil
	}
	pageBytes := int64(metalKVPageTokens) * int64(kvHeads) * int64(headDim) * 4 * int64(attentionLayers)
	return metalPoolPages(int64(cfg.pagedTokens), cfg.pagedBytes, pageBytes)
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
	reserved = bytes
	if tokens > 0 {
		reserved = count * pageBytes
	}
	return int(count), reserved, nil
}

type metalPagedAttention interface {
	RecordPagedAttentionF16KV(q, k, v, inv, out, table buffer, slabs []buffer, states []uint32,
		heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, tableStride, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error
}

// All attention layers share physical page IDs. Each layer owns its paired
// K/V slabs, and a slot's table maps logical blocks to physical page IDs.
type metalPagedKV struct {
	maxPages  int
	stride    int
	pages     [][]uint32
	refs      []int32
	free      []uint32
	pageCache []*metalCachedPage
	byHash    map[metalKVHash]*metalCachedPage
	idle      list.List
	states    list.List
	rootHash  metalKVHash
	matched   []uint32
	slabs     [][]buffer
	table     buffer
	tableHost []float32
	ends      []int
	dirty     bool
	alloc     func(int) (buffer, error)
}

func newMetalPagedKV(d *Decoder, slots, pages int) (*metalPagedKV, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	p := &metalPagedKV{
		maxPages: pages, stride: metalKVPages(d.maxLen),
		pages: make([][]uint32, slots), slabs: make([][]buffer, len(d.blocks)),
		ends: make([]int, slots), alloc: dev.NewDecodeF16KVBuffer,
		byHash: make(map[metalKVHash]*metalCachedPage),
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
			p.slabs[i] = []buffer{layer.kC, layer.vC}
		}
	}
	p.addPages(min(p.maxPages, metalKVSlabPages))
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

func (p *metalPagedKV) grow(d *Decoder) error {
	n := min(metalKVSlabPages, p.maxPages-len(p.refs))
	size := n * metalKVPageTokens * d.kvDim
	allocated := make([]buffer, 0, len(p.slabs)*2)
	for _, layer := range p.slabs {
		if len(layer) == 0 {
			continue
		}
		for range 2 {
			buf, err := p.alloc(size)
			if err != nil {
				for _, b := range allocated {
					b.Release()
				}
				return err
			}
			allocated = append(allocated, buf)
		}
	}
	index := 0
	for i, layer := range p.slabs {
		if len(layer) != 0 {
			p.slabs[i] = append(layer, allocated[index:index+2]...)
			index += 2
		}
	}
	d.all = append(d.all, allocated...)
	p.addPages(n)
	return nil
}

func (p *metalPagedKV) trim(slot, keep int) {
	for _, id := range p.pages[slot][keep:] {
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
	p.tableHost[slot*p.stride+len(p.pages[slot])] = math.Float32frombits(id)
	p.pages[slot] = append(p.pages[slot], id)
	p.refs[id]++
	p.dirty = true
}

func (b *batchedMetalDecoder) cacheBase(seq *metalBatchSequence) uint32 {
	if b.paged != nil {
		return uint32(seq.slot)
	}
	return uint32(seq.slot * b.model.maxLen * b.model.kvDim)
}

var errMetalKVPoolExhausted = errors.New("nlp/gpu: paged Metal KV pool exhausted")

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
	for need > len(p.free)+p.idle.Len()+p.maxPages-len(p.refs) {
		oldest := -1
		for i, seq := range b.slots {
			if seq == nil && len(p.pages[i]) > 0 && (oldest < 0 || b.prefixes[i].used < b.prefixes[oldest].used) {
				oldest = i
			}
		}
		if oldest < 0 {
			return errMetalKVPoolExhausted
		}
		p.trim(oldest, 0)
		b.dropSlotPrefix(oldest)
	}
	for len(p.free) < need && len(p.refs) < p.maxPages {
		if err := p.grow(b.model); err != nil {
			return err
		}
	}
	for i, seq := range b.active[:rows] {
		for end := metalKVPages(p.ends[i]); len(p.pages[seq.slot]) < end; {
			p.appendPage(seq.slot, b.takePagedPage())
		}
	}
	return nil
}

func (b *batchedMetalDecoder) sharePagedPrefixes(forks []promptPrefixFork) error {
	p := b.paged
	for _, fork := range forks {
		source, ok := fork.source.(*metalBatchSequence)
		target, targetOK := fork.target.(*metalBatchSequence)
		if !ok || !targetOK || source == target || source.decoder != b || target.decoder != b ||
			b.slots[source.slot] != source || b.slots[target.slot] != target ||
			fork.length <= target.length || fork.length > source.length || fork.length%metalKVPageTokens != 0 ||
			(b.model.qwen35 != nil && fork.length != source.length) {
			return fmt.Errorf("nlp/gpu: invalid shared Metal KV prefix")
		}
	}
	for _, fork := range forks {
		source, target := fork.source.(*metalBatchSequence), fork.target.(*metalBatchSequence)
		p.trim(target.slot, 0)
		for _, id := range p.pages[source.slot][:metalKVPages(fork.length)] {
			p.appendPage(target.slot, id)
		}
		b.dropSlotPrefix(target.slot)
		target.length = fork.length
	}
	return nil
}
