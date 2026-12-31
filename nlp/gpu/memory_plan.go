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
	// Q4Values stores the values of a paged Q8 pool in four bits, see
	// [WithMetalKVQ8Q4]. It requires Q8 and Paged.
	Q4Values bool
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

// prepareMetalMemory folds any embedded predictor into a private copy
// of the profile and returns the additional scratch and cache bytes.
func (m *ModelMemory) prepareMetalMemory(req MetalMemoryRequest) (int64, error) {
	if req.Slots < 1 || req.Slots > 512 {
		return 0, fmt.Errorf("nlp/gpu: Metal sequence capacity %d outside [1,512]", req.Slots)
	}
	if req.Context < 0 || req.Context > m.TrainedContext || m.TrainedContext <= 0 {
		return 0, fmt.Errorf("nlp/gpu: %s cache limit %d outside [0,%d]", m.architecture, req.Context, m.TrainedContext)
	}
	if req.PoolTokens > 0 && int64(req.Context) > req.PoolTokens {
		return 0, fmt.Errorf("nlp/gpu: requested context exceeds the configured shared KV token budget")
	}
	storage := m.requestFormat(req)
	if req.UseDraft {
		if req.Paged || m.Draft == nil {
			return 0, fmt.Errorf("nlp/gpu: MTP requires contiguous KV and an embedded draft")
		}
		draft := m.Draft
		targetKV, present := m.KVPerToken[storage]
		kv, ok := draft.KVPerToken[storage]
		if !present || !ok || targetKV < 0 || kv < 0 || kv > math.MaxInt64-targetKV ||
			draft.FixedScratch > math.MaxInt64-m.FixedScratch ||
			draft.ScratchPerRow > math.MaxInt64-m.ScratchPerRow ||
			draft.StatePerStream > math.MaxInt64-m.StatePerStream {
			return 0, fmt.Errorf("nlp/gpu: invalid embedded draft memory geometry")
		}
		m.KVPerToken = maps.Clone(m.KVPerToken)
		m.KVPerToken[storage] += kv
		m.FixedScratch += draft.FixedScratch
		// Each first MTP draft needs a draft row and a second target
		// row. Deeper drafts fill the last weight read of the target
		// pass. All fit in the verification window, even when more
		// slots are available for ordinary decoding.
		proposals := min(req.Slots, batchedLookupRows/2)
		target := max(req.Slots, mtpRows(req.Slots))
		if err := m.reserveLogits(proposals); err != nil {
			return 0, err
		}
		if err := m.reserveLogits(target); err != nil {
			return 0, err
		}
		m.logitRowBytes = 0 // target storage is already included
		m.ScratchPerRow += draft.ScratchPerRow
		m.StatePerStream += draft.StatePerStream
	}
	if req.ScratchRows < 0 || req.WeightCacheBytes < 0 || m.ScratchPerRow < 0 ||
		int64(max(0, req.ScratchRows-1)) > (math.MaxInt64-req.WeightCacheBytes)/max(1, m.ScratchPerRow) {
		return 0, fmt.Errorf("nlp/gpu: invalid Metal scratch or cache budget")
	}
	if req.Q4Values && (!req.Q8 || !req.Paged) {
		return 0, fmt.Errorf("nlp/gpu: four-bit KV values need Q8 pages in a shared pool")
	}
	extra := int64(max(0, req.ScratchRows-1))*m.ScratchPerRow + req.WeightCacheBytes
	if req.Q8 && !req.Paged && !m.SupportsQ8KV {
		return 0, fmt.Errorf("nlp/gpu: %s does not support a contiguous Q8 KV cache", m.architecture)
	}
	if req.Q8 && req.Paged && !m.SupportsPagedQ8KV {
		return 0, fmt.Errorf("nlp/gpu: %s does not support Q8 pages in a shared pool", m.architecture)
	}
	if !req.Paged {
		if m.contiguousLimit > 0 && max(1, req.Context) > m.contiguousLimit/req.Slots {
			return 0, fmt.Errorf("nlp/gpu: %s context exceeds the Metal KV buffer limit for %d slots", m.architecture, req.Slots)
		}
		if req.PoolTokens != 0 || req.PoolBytes != 0 {
			return 0, fmt.Errorf("nlp/gpu: a shared pool requires paged Metal KV")
		}
		return extra, nil
	}
	if !m.Batchable || m.reconstructedMLA || (storage != kvF16 && storage != kvQ8 && storage != kvQ8Q4) || len(m.windowKV) != 0 {
		return 0, fmt.Errorf("nlp/gpu: %s does not support a shared pool with this KV storage", m.architecture)
	}
	perToken := m.RequestKVBytes(req)
	if perToken < 1 || perToken > math.MaxInt64/metalKVPageTokens {
		return 0, fmt.Errorf("nlp/gpu: invalid Metal KV page size")
	}
	return extra, nil
}

// MinimumMetalBudget returns the smallest working set in bytes that
// [ModelMemory.PlanMetalMemory] accepts for req, ignoring req.Budget.
// An automatic context requires space for at least one token. An
// automatic shared pool needs enough whole pages for one such context.
func (m ModelMemory) MinimumMetalBudget(req MetalMemoryRequest) (int64, error) {
	extra, err := m.prepareMetalMemory(req)
	if err != nil {
		return 0, err
	}
	fixed, err := m.fixedMetalBytes(req.Slots)
	if err != nil {
		return 0, err
	}
	if extra > math.MaxInt64-fixed {
		return 0, fmt.Errorf("nlp/gpu: Metal working set exceeds addressable memory")
	}
	base := fixed + extra
	context := max(1, req.Context)
	perToken, ok := m.KVPerToken[m.requestFormat(req)]
	if !ok || perToken < 0 || perToken > math.MaxInt64/int64(req.Slots) {
		return 0, fmt.Errorf("nlp/gpu: invalid %s decoder memory geometry", m.architecture)
	}
	if !req.Paged {
		kv, ok := m.contextBytes(context, req.Slots, perToken*int64(req.Slots), math.MaxInt64-base)
		if !ok {
			return 0, fmt.Errorf("nlp/gpu: Metal KV exceeds addressable memory")
		}
		return base + kv, nil
	}
	if req.PoolTokens == 0 && req.PoolBytes == 0 {
		req.PoolTokens = int64(context)
	}
	pages, pool, err := metalPoolPages(req.PoolTokens, req.PoolBytes, perToken*metalKVPageTokens)
	if err != nil {
		return 0, err
	}
	required := metalKVPages(context)
	if required > pages {
		return 0, fmt.Errorf("nlp/gpu: shared Metal KV pool cannot hold %d tokens", context)
	}
	table := 4 * int64(required) * int64(req.Slots)
	if pool > math.MaxInt64-base || table > math.MaxInt64-base-pool {
		return 0, fmt.Errorf("nlp/gpu: Metal KV pool and table exceed addressable memory")
	}
	return base + pool + table, nil
}

const (
	mlaMinWideKeys           = 16385
	mlaLongWideKeys          = 32769
	mlaOrdinaryScoreBytes    = 16 << 20
	mlaMaxWideKeys           = 65536
	mlaMinWideQueries        = 8
	mlaMaxWideQueries        = 32
	mlaScoreBytesPerQueryKey = 16 * 4 // 16 heads, float32 scores
)

// MLAPrefillWorkspace returns the optional score buffer size for compact
// DeepSeek prefill after fixing all selected slot, context and KV capacities.
// The byte budget already excludes the caller's margin. The first useful
// allowance fits sixteen queries at the medium-context boundary or eight
// at the long-context boundary. Allocation is lazy in both cases.
func (m ModelMemory) MLAPrefillWorkspace(req MetalMemoryRequest, capacity MetalMemoryCapacity) int64 {
	if !m.wideMLAPrefill || m.f32KV || req.Q8 || capacity.Context < mlaMinWideKeys {
		return 0
	}
	req.Context = capacity.Context
	if req.Paged {
		req.PoolTokens = 0
		req.PoolBytes = capacity.PoolBytes
	}
	minimum, err := m.MinimumMetalBudget(req)
	if err != nil || minimum >= req.Budget {
		return 0
	}
	limit := int64(min(capacity.Context, mlaMaxWideKeys)) * mlaMaxWideQueries * mlaScoreBytesPerQueryKey
	bytes := min(limit, req.Budget-minimum) &^ 3
	// Above 32K keys the existing long path can use eight queries.
	// At the first medium-context boundary, sixteen fit in a wider tile.
	minimumTile := int64(mlaLongWideKeys * mlaMinWideQueries * mlaScoreBytesPerQueryKey)
	if capacity.Context < mlaLongWideKeys {
		minimumTile = mlaMinWideKeys * 16 * mlaScoreBytesPerQueryKey
	}
	if bytes < minimumTile {
		return 0
	}
	return bytes
}

// PlanMetalMemory applies the decoder's working-set check to a prospective
// layout. It accounts for lazy scratch and optional caches before sizing KV.
func (m ModelMemory) PlanMetalMemory(req MetalMemoryRequest) (MetalMemoryCapacity, error) {
	extra, err := m.prepareMetalMemory(req)
	if err != nil {
		return MetalMemoryCapacity{}, err
	}
	if req.Budget < 0 {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: invalid Metal scratch or cache budget")
	}
	storage := m.requestFormat(req)
	if extra > req.Budget {
		return MetalMemoryCapacity{}, fmt.Errorf("nlp/gpu: Metal scratch and weight cache need %d more bytes", extra-req.Budget)
	}
	budget := req.Budget - extra
	if !req.Paged {
		context, err := m.fitContext(req.Context, m.TrainedContext, req.Slots, storage, budget, true, 0)
		return MetalMemoryCapacity{Context: context}, err
	}
	fixed, err := m.fixedMetalBytes(req.Slots)
	if err != nil {
		return MetalMemoryCapacity{}, err
	}
	perToken := m.RequestKVBytes(req)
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
