package gpu

import (
	"fmt"
	"maps"
	"math"
)

// MetalMemoryRequest specifies the working set available to a model.
type MetalMemoryRequest struct {
	// Budget is the available working set after subtracting the host margin.
	Budget int64
	// Slots is the number of logical decode sequences to reserve.
	Slots int
	// Context is the requested context per sequence, or zero to choose the largest that fits.
	Context int
	// ScratchRows reserves lazy scratch for the given prefill chunk size.
	ScratchRows int
	// WeightCacheBytes reserves optional expanded weights.
	WeightCacheBytes int64
	// Paged selects a pool shared by the decode sequences, binary16 unless Q8 is set.
	Paged bool
	// PoolTokens requests a particular paged pool capacity, rounded up to a page.
	PoolTokens int64
	// PoolBytes caps the shared pool in bytes and is exclusive with PoolTokens.
	PoolBytes int64
	// Q8 requests quantized KV storage: a contiguous single-sequence cache,
	// or Q8 pages when Paged is set.
	Q8 bool
	// UseDraft reserves the embedded MTP decoder and its verification buffers.
	UseDraft bool
}

// MetalMemoryCapacity describes the context and shared-pool capacity that fit.
type MetalMemoryCapacity struct {
	// Context is the maximum context per sequence.
	Context int
	// PoolTokens is the number of shared KV token slots after page rounding.
	PoolTokens int64
	// PoolBytes is the reserved working set for the shared KV pool.
	PoolBytes int64
}

// PlanMetalMemory applies the decoder's working-set check to a prospective
// layout. It accounts for lazy scratch and optional caches before sizing KV.
func (m ModelMemory) PlanMetalMemory(req MetalMemoryRequest) (MetalMemoryCapacity, error) {
	if req.Slots < 1 || req.Slots > 512 {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: Metal sequence capacity %d outside [1,512]", req.Slots)
	}
	if req.Context < 0 || req.Context > m.TrainedContext || m.TrainedContext <= 0 {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: %s cache limit %d outside [0,%d]", m.architecture, req.Context, m.TrainedContext)
	}
	if req.PoolTokens > 0 && int64(req.Context) > req.PoolTokens {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: requested context exceeds the configured shared KV token budget")
	}
	storage := m.kvFormat(req.Q8)
	if req.UseDraft {
		if req.Paged || m.Draft == nil {
			return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: MTP requires contiguous KV and an embedded draft")
		}
		draft := m.Draft
		kv, ok := draft.KVPerToken[storage]
		if !ok || kv > math.MaxInt64-m.KVPerToken[storage] ||
			draft.FixedScratch > math.MaxInt64-m.FixedScratch ||
			draft.ScratchPerRow > math.MaxInt64-m.ScratchPerRow ||
			draft.StatePerStream > math.MaxInt64-m.StatePerStream {
			return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: invalid embedded draft memory geometry")
		}
		m.KVPerToken = maps.Clone(m.KVPerToken)
		m.KVPerToken[storage] += kv
		m.FixedScratch += draft.FixedScratch
		// Each MTP proposal needs a draft row and a second target
		// row. Both fit in the verification window, even when more
		// slots are available for ordinary decoding.
		proposals := min(req.Slots, batchedLookupRows/2)
		target := max(req.Slots, min(2*req.Slots, batchedLookupRows))
		if err := m.reserveLogits(proposals); err != nil {
			return MetalMemoryCapacity{}, err
		}
		if err := m.reserveLogits(target); err != nil {
			return MetalMemoryCapacity{}, err
		}
		m.logitRowBytes = 0 // target storage is already included
		m.ScratchPerRow += draft.ScratchPerRow
		m.StatePerStream += draft.StatePerStream
	}
	if req.Budget < 0 || req.ScratchRows < 0 || req.WeightCacheBytes < 0 || m.ScratchPerRow < 0 ||
		int64(max(0, req.ScratchRows-1)) > (math.MaxInt64-req.WeightCacheBytes)/max(1, m.ScratchPerRow) {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: invalid Metal scratch or cache budget")
	}
	extra := int64(max(0, req.ScratchRows-1))*m.ScratchPerRow + req.WeightCacheBytes
	if extra > req.Budget {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: Metal scratch and weight cache need %d more bytes", extra-req.Budget)
	}
	budget := req.Budget - extra
	if req.Q8 && !req.Paged && !m.SupportsQ8KV {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: %s does not support a contiguous Q8 KV cache", m.architecture)
	}
	if req.Q8 && req.Paged && !m.SupportsPagedQ8KV {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: %s does not support Q8 pages in a shared pool", m.architecture)
	}
	if !req.Paged {
		if req.PoolTokens != 0 || req.PoolBytes != 0 {
			return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: a shared pool requires paged Metal KV")
		}
		context, err := m.fitContext(req.Context, m.TrainedContext, req.Slots, storage, budget, true, 0)
		return MetalMemoryCapacity{Context: context}, err
	}
	if !m.Batchable || (storage != kvF16 && storage != kvQ8) || len(m.windowKV) != 0 {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: %s does not support a shared pool with this KV storage", m.architecture)
	}
	fixed, err := m.fixedMetalBytes(req.Slots)
	if err != nil {
		return MetalMemoryCapacity{}, err
	}
	perToken := m.KVBytes(req.Q8)
	if perToken < 1 || perToken > math.MaxInt64/metalKVPageTokens {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: invalid Metal KV page size")
	}
	pageBytes := perToken * metalKVPageTokens
	available := budget - fixed
	pages, pool, err := plannedMetalPool(req, m.TrainedContext, available, pageBytes)
	if err != nil {
		return MetalMemoryCapacity{}, err
	}
	tokens := int64(pages) * metalKVPageTokens
	context := req.Context
	if context == 0 && pool <= available {
		context = metalKVTableLimit(int(min(int64(m.TrainedContext), tokens)), req.Slots, available-pool)
	}
	if int64(context) > tokens {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: shared Metal KV pool holds %d tokens, need %d", tokens, context)
	}
	context, err = m.fitContext(context, m.TrainedContext, req.Slots, storage, budget, true, pool)
	if err != nil {
		return MetalMemoryCapacity{}, err
	}
	return MetalMemoryCapacity{Context: context, PoolTokens: tokens, PoolBytes: pool}, nil
}

func plannedMetalPool(req MetalMemoryRequest, trained int, available, pageBytes int64) (int, int64, error) {
	if available < 0 {
		return 0, 0, fmt.Errorf("nlp/gpu: Metal weights and state need %d more bytes before reserving KV", -available)
	}
	if available < pageBytes {
		return 0, 0, fmt.Errorf("nlp/gpu: one Metal KV page needs %d more bytes", pageBytes-available)
	}
	if req.PoolBytes != 0 || req.PoolTokens != 0 {
		return metalPoolPages(req.PoolTokens, req.PoolBytes, pageBytes)
	}
	// One full request needs a KV page and a four-byte table entry for
	// every slot, even though the cache pages themselves are shared.
	tableRowBytes := 4 * int64(req.Slots)
	if available-pageBytes < tableRowBytes {
		return 0, 0, fmt.Errorf("nlp/gpu: one Metal KV page and its table exceed the available budget")
	}
	maximum := min(available/(pageBytes+tableRowBytes), int64(math.MaxUint32))
	context := int64(req.Context)
	if context == 0 {
		context = min(int64(trained), maximum*metalKVPageTokens)
	}
	contextPages := int64(metalKVPages(int(context)))
	if contextPages < 1 || contextPages > maximum {
		return 0, 0, fmt.Errorf("nlp/gpu: shared Metal KV cannot hold a full %d-token request and its page table", context)
	}
	maximum = min((available-contextPages*tableRowBytes)/pageBytes, int64(math.MaxUint32))
	// The automatic pool reserves a full request and room for up to 32 Ki
	// tokens per additional slot. Admission checks live context separately.
	additional := min(context, 32<<10)
	capacity := maximum * metalKVPageTokens
	if int64(req.Slots-1) <= (capacity-context)/additional {
		capacity = context + int64(req.Slots-1)*additional
	}
	return metalPoolPages(capacity, 0, pageBytes)
}
