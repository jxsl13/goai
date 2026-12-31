package gpu

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/tensor"
)

type metalBatchAttention interface {
	RecordBatchedAttentionF16KV(q, k, v, inv, kc, vc, out buffer, states []uint32,
		heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error
}

// batchedMetalDecoder serves independent binary16 KV slots with shared
// resident weights. It serializes decode and prefill calls.
type batchedMetalDecoder struct {
	mu               sync.Mutex
	cacheWeights     bool
	shortPrefillTile int
	minSharedRows    int
	shortForkRows    int
	firstPageRows    int
	mlx4PromptPeers  bool
	sampleRowLimit   int
	llamaSampleMin   int
	denseSampleRows  int
	mlaPrefillRows   int
	denseTile        int
	model            *Decoder
	experts          gpudecode.ExpertStream // never replaced, or nil
	merged           mergedExpertBuffers
	latentWindow     buffer
	reconstructed    [][]metalRectKV
	slots            []*metalBatchSequence
	active           []*metalBatchSequence
	seen             []bool
	tokens           []int
	states           []uint32
	deltaStates      []uint32
	prefillZero      growBuffer
	rotary           mediaRotary
	rowAngles        buffer // angles of the pass being recorded, or nil without media positions
	historySpans     [][4]uint32
	prefixes         []metalSlotPrefix
	checkpointBytes  int
	replayBudget     int
	shareReplayKV    bool
	replayDepth      int // planned snapshots per stream, including the final prompt
	prefixEpoch      uint64
	slotSimilarity   *float32
	slotOnly         bool
	folds            qwen35Folds
	lookupAccepted   []int
	logitsRow        growBuffer // see metalLogitsRow
	logitsRowHost    []float32
	mtp              *metalBatchMTP
	paged            *metalPagedKV
	disk             *metalKVDisk
	nextDecode       recorder
	ahead            metalDecodeAhead
	recording        time.Duration // spent on recording the last forward pass
	nextStates       []uint32      // ordered (cache base, position) pairs of the staged decode
	lora             *metalLoRA
	control          []buffer // per-layer control vector; nil entries add nothing
}

const metalBatchTile = 512

// Select the largest complete tile allowed by the row budget.
func mlaBatchTile(rows int) int {
	switch {
	case rows >= 2048:
		return 2048
	case rows >= 1024:
		return 1024
	default:
		return metalBatchTile
	}
}

// A prompt ending one row before a full tile commonly has its sampling token
// held back. Finishing that tail in one pass avoids projecting the prefix again.
func mlaPromptTile(remaining, budget, pos, maxKeys int) int {
	// Finish the old context range with its existing physical partition.
	if pos < mlaStreamMaxKeys {
		maxKeys = min(maxKeys, mlaStreamMaxKeys)
	}
	limit := min(budget, maxKeys-pos)
	width := mlaBatchTile(min(remaining, limit))
	if remaining <= limit && isWideMLATile(remaining) && pos+remaining <= mlaStreamMaxKeys {
		width = remaining
	}
	// Widen only where the extra queries can share a reconstructed K/V tile.
	if pos+width < mlaStreamMinKeys {
		return metalBatchTile
	}
	return width
}

func (b *batchedMetalDecoder) mlaTile(remaining, pos int) int {
	maxKeys := mlaStreamMaxKeys
	if b.model.mlaLongPrefill {
		maxKeys = mlaLongMaxKeys
	}
	return mlaPromptTile(remaining, b.mlaPrefillRows, pos, maxKeys)
}

// Include the sampling token when it completes a wide tile and holding it
// back would split the preceding queries across multiple GPU passes.
func (b *batchedMetalDecoder) sampleMLATile(rows, pos int) bool {
	if rows > b.mlaPrefillRows || (rows != 1024 && rows != 2048) {
		return false
	}
	return b.mlaTile(rows, pos) == rows && b.mlaTile(rows-1, pos) < rows-1
}

var _ gpudecode.BatchedLlamaPrefiller = (*batchedMetalDecoder)(nil)

func (b *batchedMetalDecoder) withBatchResources(run func() error) error {
	if scope := b.model.ops.withDecodeResources; scope != nil {
		return scope(run)
	}
	return run()
}

func (b *batchedMetalDecoder) spreadsPrefill() bool {
	return b.model != nil && b.model.qwen35 != nil && b.mtp == nil
}

// NewBatchedQuantMetalFromGGUF serves dense Llama-style, Nemotron, DeepSeek-V2 and Qwen3.5 sequences from a
// single set of mapped Metal weights. Keep raw open until Close. Reserve one
// slot per sequence in [1,512]. A zero context limit uses the model's default.
// NewSequence returns nil when every slot is live. A failed Qwen3.5 GPU call
// invalidates the affected recurrent slots so they can be reserved again.
// With at least 64 reserved slots, wide projections may retain F16 expansions
// within the shared Metal weight-cache budget.
func NewBatchedQuantMetalFromGGUF(raw *gguf.RawFileHandle, maxSequences, contextLimit int, options ...MetalBatchOption) (gpudecode.BatchedLlama, error) {
	if maxSequences < 1 || maxSequences > 512 {
		return nil, fmt.Errorf("nlp/gpu: Metal sequence capacity %d outside [1,512]", maxSequences)
	}
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp/gpu: nil Metal batch GGUF")
	}
	var config metalBatchConfig
	for _, option := range options {
		option(&config)
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	if err := config.validateMLALayout(arch); err != nil {
		return nil, err
	}
	if config.slotOnly && config.disk != nil {
		return nil, fmt.Errorf("nlp/gpu: slot-only prompt reuse cannot use a disk cache")
	}
	if v := config.slotSimilarity; v != nil && !(*v >= 0 && *v <= 1) {
		return nil, fmt.Errorf("nlp/gpu: slot prompt similarity must be between 0 and 1")
	}
	if config.pagedBytes < 0 || config.pagedTokens < 0 || (config.pagedBytes > 0 && config.pagedTokens > 0) {
		return nil, fmt.Errorf("nlp/gpu: Metal KV pool requires a nonnegative byte or token budget")
	}
	if config.q8KV && !config.usesPagedKV() {
		return nil, fmt.Errorf("nlp/gpu: Q8 Metal KV needs a paged KV pool")
	}

	if len(config.cpuExperts) > 0 && raw.Metadata["general.architecture"] != "qwen35moe" {
		return nil, fmt.Errorf("nlp/gpu: CPU expert placement requires a qwen35moe checkpoint")
	}
	if config.expertSlots != 0 && raw.Metadata["general.architecture"] != "qwen35moe" {
		return nil, fmt.Errorf("nlp/gpu: reading experts on demand requires a qwen35moe checkpoint")
	}
	if config.cpuPrefill {
		switch arch {
		case "deepseek2", "gemma3", "qwen35moe", qwen4Arch:
			return nil, fmt.Errorf("nlp/gpu: CPU prefill requires a dense Qwen3.5 or Llama-style checkpoint")
		}
	}
	if len(config.cpuFFN) > 0 {
		switch raw.Metadata["general.architecture"] {
		case "deepseek2", "gemma3", "qwen35", "qwen35moe", qwen4Arch:
			return nil, fmt.Errorf("nlp/gpu: CPU FFN placement requires a dense Llama-style checkpoint")
		}
		if len(config.lora) > 0 {
			return nil, fmt.Errorf("nlp/gpu: CPU FFN placement cannot apply LoRA adapters")
		}
	}
	var d *Decoder
	var err error
	switch raw.Metadata["general.architecture"] {
	case "deepseek2":
		if config.q8KV || len(config.lora) > 0 {
			return nil, fmt.Errorf("nlp/gpu: batched DeepSeek requires F16 latent storage without LoRA")
		}
		d, err = newQuantDeepSeekV2MetalFromGGUF(raw, contextLimit, !config.reconstructedMLA, kvF16, maxSequences, config)
	case "gemma3":
		d, err = newGemma3Decoder(raw, contextLimit, maxSequences, config)
	case "nemotron":
		d, err = newNemotronDecoderMetal(raw, contextLimit, maxSequences, config)
	case "qwen35", "qwen35moe", qwen4Arch:
		if arch == qwen4Arch && !config.usesPagedKV() {
			// The block index shares the pages of the KV pool.
			config.pagedTokens = maxSequences * cmp.Or(contextLimit, qwen35DefaultContext)
		}
		d, err = newQuantQwen35MetalFromGGUF(raw, contextLimit, maxSequences, qwen35MetalConfig{
			prefillRows: 1024, kvStorage: kvF16, pool: config,
		})
	default:
		d, err = newQuantMetalFromGGUF(raw, contextLimit, maxSequences, config)
	}
	if err != nil {
		return nil, err
	}
	if (d.kvStorage != kvF16 && (d.kvStorage != kvQ8 || !d.metalKVLayout.q8)) || (d.qwen35 == nil && !d.mla && !denseMetalBatchEligible(d)) || d.v > math.MaxInt32/maxSequences {
		d.Release()
		return nil, fmt.Errorf("nlp/gpu: incompatible geometry for batched Metal")
	}
	d.SetFastCachedAttention(config.fastCachedAttention)
	batch := &batchedMetalDecoder{model: d, experts: d.expertStream, cacheWeights: config.cacheWeights(maxSequences), slots: make([]*metalBatchSequence, maxSequences),
		slotSimilarity: config.slotSimilarity, slotOnly: config.slotOnly,
		active: make([]*metalBatchSequence, maxSequences), seen: make([]bool, maxSequences),
		tokens: make([]int, maxSequences), states: make([]uint32, 2*maxSequences)}
	if d.mlaStreamPrefill && d.fastCachedAttention {
		batch.mlaPrefillRows = config.mlaPrefillRows
		// This shape has a dense first block followed by resident routed experts.
		d.mlaLongPrefill = config.mlaPrefillRows >= 1024 && len(config.cpuExperts) == 0 && d.hasLongMLAStem()
	}
	if config.reconstructedMLA {
		if err := batch.initReconstructedKV(); err != nil {
			batch.Close()
			return nil, err
		}
	}
	if d.mlaCompact {
		dev, err := metalFactory()
		if err != nil {
			batch.Close()
			return nil, err
		}
		batch.latentWindow, err = dev.NewDecodeF16KVBuffer((d.maxLen + 2*mlaTailRows) * d.kvDim)
		if err != nil {
			batch.Close()
			return nil, err
		}
		d.all = append(d.all, batch.latentWindow)
	}
	if config.usesPagedKV() && !config.q8KV && len(config.lora) == 0 && len(config.cpuExperts) == 0 {
		// Phi packs gate and up together. Check the mapped down
		// projection, which stays intact on all measured families.
		if len(d.blocks) > 0 && !batch.cacheWeights && !config.cpuPrefill && len(config.cpuFFN) == 0 &&
			raw.Tensors["blk.0.ffn_up.weight"].GGType == uint32(gguf.Q4_K) {
			if down, ok := d.blocks[0].wD.(quantLinear); ok && !down.float32Projection {
				if policy, ok := down.w.(interface{ FirstPageForkRows() (int, int, int) }); ok {
					batch.minSharedRows, batch.shortForkRows, batch.firstPageRows = policy.FirstPageForkRows()
				}
				if policy, ok := down.w.(interface{ DensePromptSampleRows() int }); ok {
					batch.denseSampleRows = policy.DensePromptSampleRows()
				}
			}
		}
		batch.sampleRowLimit = d.shortPromptSampleRows()
		if batch.sampleRowLimit == 64 && d.denseQwen35() && d.d == 4096 {
			batch.mlx4PromptPeers = qwen35MLX4Gates(raw, len(d.blocks))
		}
		if arch == "llama" && !batch.cacheWeights && !config.cpuPrefill && len(config.cpuFFN) == 0 {
			batch.llamaSampleMin = d.llamaPromptMinRows()
		}
	}

	// Only mapped projections with a backend tile policy opt in.
	// Keep dense mixed-step alignment separate from short Qwen prompts.
	if len(config.lora) == 0 && len(d.blocks) > 0 {
		if gate, ok := firstMetalGate(d.blocks).(quantLinear); ok && !gate.float32Projection {
			if policy, ok := gate.w.(interface{ ShortPrefillTile() int }); ok {
				arch := raw.Metadata["general.architecture"]
				switch {
				case d.qwen35 == nil && (batch.cacheWeights || arch == "llama"):
					batch.denseTile = policy.ShortPrefillTile()
				case !batch.cacheWeights && (arch == "qwen3" || arch == "qwen35" && config.usesPagedKV()):
					batch.shortPrefillTile = policy.ShortPrefillTile()
				}
			}
		}
	}
	if d.qwen35 != nil {
		batch.deltaStates = make([]uint32, 2*maxSequences)
	}
	if d.metalKVLayout.pages > 0 {
		batch.paged, err = newMetalPagedKV(d, maxSequences, d.metalKVLayout)
		if err != nil {
			batch.Close()
			return nil, err
		}
	}
	if err := batch.setupLoRA(config.lora); err != nil {
		batch.Close()
		return nil, err
	}
	if err := batch.setupControlVector(config.controlVector); err != nil {
		batch.Close()
		return nil, err
	}
	if config.disk != nil {
		if err := batch.setupKVDisk(raw, config); err != nil {
			batch.Close()
			return nil, err
		}
	}
	if config.headScreen {
		if err := batch.setupHeadScreen(raw); err != nil {
			batch.Close()
			return nil, err
		}
	}
	batch.setupDecodeAhead(raw)
	return batch, nil
}

type metalBatchSequence struct {
	decoder      *batchedMetalDecoder
	slot         int
	length       int
	mtp          *metalMTPSlot
	shiftState   metalBlockCheckpoint // private to this live request
	livePrefix   bool                 // admitted from a completed continuation
	replayPrefix bool                 // extending a saved prompt or its spare-slot copy
	cachedBlocks int
	cachedHash   metalKVHash
	promptTail   metalPrefixDigest
	maxSnapshots int
	cacheBytes   int64
	keepSlotKV   bool
	lora         []float32 // adapter scales; nil uses the decoder defaults
	prompt       []int     // Qwen4 reads the n-gram rows of the next tokens ahead
	media        []mediaSpan
}

func (s *metalBatchSequence) Len() int {
	s.decoder.mu.Lock()
	defer s.decoder.mu.Unlock()
	return s.length
}
func (s *metalBatchSequence) Release() {
	d := s.decoder
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.slots[s.slot] == s {
		// A reused slot can have the same position but different KV or adapter scales.
		d.dropNextDecode()
		s.releaseShiftState()
		d.slots[s.slot] = nil
		if d.paged != nil {
			if s.length > 0 && d.prefixes != nil && len(d.prefixes[s.slot].live) == s.length {
				d.paged.trim(s.slot, metalKVPages(s.length))
			} else {
				d.paged.trim(s.slot, 0)
				d.dropSlotPrefix(s.slot)
			}
		}
		if s.keepSlotKV {
			d.trimPagedPrompts(s.cacheBytes, true)
		} else if s.cacheBytes != 0 {
			d.trimPromptCache(max(s.cacheBytes, 0))
		}
	}
}

func (b *batchedMetalDecoder) NewSequence() gpudecode.BatchSequence {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil {
		return nil
	}
	for i, current := range b.slots {
		if current == nil {
			if b.paged != nil {
				b.paged.trim(i, 0)
			}
			b.dropSlotPrefix(i)
			seq := &metalBatchSequence{decoder: b, slot: i}
			b.slots[i] = seq
			return seq
		}
	}
	return nil
}

var _ gpudecode.Positioner = (*batchedMetalDecoder)(nil)

func (b *batchedMetalDecoder) AdvanceUncomputed(handle gpudecode.BatchSequence, position int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	seq, ok := handle.(*metalBatchSequence)
	if b.model == nil || !ok || seq == nil || seq.decoder != b || b.slots[seq.slot] != seq {
		return fmt.Errorf("nlp/gpu: invalid Metal calibration sequence")
	}
	if seq.length != 0 || b.mtp != nil {
		return fmt.Errorf("nlp/gpu: calibration positioning requires a fresh sequence without draft state")
	}
	if position < 0 || position > b.model.maxLen {
		return fmt.Errorf("nlp/gpu: Metal calibration position %d outside [0,%d]", position, b.model.maxLen)
	}
	if b.paged != nil && position > 0 {
		b.active[0] = seq
		b.paged.ends[0] = position
		if err := b.reservePaged(1); err != nil {
			return err
		}
	}
	seq.length = position
	return nil
}

// Reserve the whole decode point before advancing any sequence. An
// oversized timing point must not commit most of the KV pool and then
// get discarded when a later sequence cannot reserve its pages.
func (b *batchedMetalDecoder) prepareCalibrationPositions(active []gpudecode.BatchSequence, position, steps int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.selectSequences(active, len(active)); err != nil {
		return err
	}
	if position < 0 || steps < 1 || position > b.model.maxLen-steps || b.mtp != nil {
		return fmt.Errorf("nlp/gpu: invalid Metal calibration batch position")
	}
	for _, seq := range b.active[:len(active)] {
		if seq.length != 0 {
			return fmt.Errorf("nlp/gpu: calibration positioning requires fresh sequences")
		}
	}
	if p := b.paged; p != nil {
		for i := range active {
			p.ends[i] = position + steps
		}
		if err := b.reservePaged(len(active)); err != nil {
			return err
		}
	}
	for _, seq := range b.active[:len(active)] {
		seq.length = position
	}
	return nil
}

func (b *batchedMetalDecoder) Ctx() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil {
		return 0
	}
	return b.model.Ctx()
}

func (b *batchedMetalDecoder) Close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.dropNextDecode()
	if b.model != nil {
		for _, seq := range b.slots {
			if seq != nil {
				seq.releaseShiftState()
			}
		}
		for i := range b.prefixes {
			b.dropSlotPrefix(i)
		}
		b.flushDisk()
		if b.disk != nil {
			b.disk.close()
			b.disk = nil
		}
		if b.paged != nil {
			for b.paged.states.Len() != 0 {
				entry := b.paged.states.Front().Value.(*metalCachedPage)
				b.releasePrefixState(b.paged.takeCheckpoint(entry))
			}
		}
		b.lora.release()
		b.lora = nil
		b.logitsRow.release()
		b.releaseControl()
		b.merged.release()
		b.prefillZero.release()
		b.folds.release()
		if b.ahead.ids != nil {
			b.ahead.ids.Release()
		}
		b.ahead = metalDecodeAhead{}
		b.rotary.release()
		b.rowAngles = nil
		if b.mtp != nil {
			b.mtp.release()
		}
		if b.model.headScreen != nil {
			b.model.headScreen.Close()
		}
		b.model.Release()
		b.model = nil
		b.reconstructed = nil
		b.paged = nil
		clear(b.slots)
		clear(b.active)
	}
}

// ProfileMetalBatchStep runs one [gpudecode.BatchedLlama.Logits] step on a
// decoder from [NewBatchedMetalFromGGUF] or [NewBatchedQuantMetalFromGGUF].
// It advances each active sequence by one token. The caller owns the returned
// logits and must call Free. Rows follow the order of active.
//
// The timestamp recorder samples up to maxEvents encoders (1 to 2048).
// Check the profile's omission counts before attributing time to individual
// operations. This diagnostic step discards any staged decode and does not
// pre-encode the following step. Ordinary calls resume staging automatically.
// Models with CPU experts or CPU feed-forward blocks require multiple command
// buffers and cannot be profiled as one step.
func ProfileMetalBatchStep(dec gpudecode.BatchedLlama, active []gpudecode.BatchSequence, tokens []int32, maxEvents int) (gpudecode.BatchLogits, backend.RecorderProfile, error) {
	b, ok := dec.(*batchedMetalDecoder)
	if !ok || b == nil {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalBatchStep requires a batched Metal decoder")
	}
	if maxEvents < 1 || maxEvents > 2048 {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalBatchStep maxEvents=%d outside [1,2048]", maxEvents)
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || b.model.ops.newProfilingRecorder == nil {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: batched Metal profiling unavailable")
	}
	if b.model.waitsForHost() {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: profiling one Metal command buffer requires GPU-resident experts and feed-forward layers")
	}
	var profile backend.RecorderProfile
	r, err := b.model.ops.newProfilingRecorder(maxEvents, &profile)
	if err != nil {
		return nil, backend.RecorderProfile{}, err
	}
	defer r.Free()
	logits, err := b.logits(active, tokens, r)
	if err != nil {
		return nil, backend.RecorderProfile{}, err
	}
	return logits, profile, nil
}

// Logits advances each listed sequence and returns independent caller-owned
// rows in the same order as active.
func (b *batchedMetalDecoder) Logits(active []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.logits(active, tokens, nil)
}

func (b *batchedMetalDecoder) logits(active []gpudecode.BatchSequence, tokens []int32, profile recorder) (gpudecode.BatchLogits, error) {
	if err := b.prepare(active, tokens); err != nil {
		return nil, err
	}
	logits, err := b.takeLogits(len(active))
	if err != nil {
		return nil, err
	}
	if err := b.forwardDecode(len(active), logits.buf, profile); err != nil {
		logits.buf.Release()
		b.invalidateRecurrent(len(active))
		return nil, err
	}
	b.advance(len(active))
	return logits, nil
}

// Decode advances each listed sequence and returns the argmax of each row.
func (b *batchedMetalDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.prepare(active, tokens); err != nil {
		return nil, err
	}
	return b.decodePrepared(len(active))
}

func (b *batchedMetalDecoder) decodePrepared(rows int) ([]int32, error) {
	d := b.model
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
	if err != nil {
		return nil, err
	}
	if err := b.forwardDecode(rows, greedyLogits{logits}, nil); err != nil {
		b.invalidateRecurrent(rows)
		return nil, err
	}
	result := make([]int32, rows)
	if err := batchArgmax(logits, d.v, result); err != nil {
		b.invalidateRecurrent(rows)
		return nil, err
	}
	b.advance(rows)
	return result, nil
}

func batchArgmax(logits buffer, vocab int, result []int32) error {
	if argmax, ok := logits.(deviceArgmaxRows); ok {
		return argmax.ArgmaxRowsInto(vocab, result)
	}
	host := make([]float32, len(result)*vocab)
	if err := logits.DownloadF32(host); err != nil {
		return err
	}
	for row := range result {
		result[row] = int32(sampling.Argmax(host[row*vocab : (row+1)*vocab]))
	}
	return nil
}

// Prefill appends independent prompts to the given sequences. It returns
// one argmax per prompt, in order. All inputs are validated before encoding,
// and sequence lengths advance only after the whole batch succeeds.
func (b *batchedMetalDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	next, _, err := b.prefill(active, prompts, prefillArgmax, nil)
	return next, err
}

func (b *batchedMetalDecoder) prefillBatchCache(active []gpudecode.BatchSequence, prompts [][]int32) error {
	_, _, err := b.prefill(active, prompts, prefillCache, nil)
	return err
}

// A prompt-level choice must fit every layer. The dense gate policy
// covers the measured 0.8B, 2B, 4B and 9B layouts. Routed layers use their expert bank.
func (d *Decoder) shortPromptSampleRows() int {
	dense := d.denseQwen35()
	if d.qwen35 == nil || len(d.blocks) == 0 || !dense && d.topK != 8 {
		return 0
	}
	if dense {
		switch d.d {
		case 1024, 2048:
			if len(d.blocks) != 24 {
				return 0
			}
		case 2560, 4096:
			if len(d.blocks) != 32 {
				return 0
			}
		default:
			return 0
		}
	}
	if d.qwen35.mlx4Experts {
		// At 32 rows the dense projections switch precision.
		// Require every bank to group the shorter expert batches.
		if d.expertStream != nil {
			return 0
		}
		for i := range d.blocks {
			bank, ok := d.blocks[i].moeBank.(interface{ GroupsMLX4Prompt(int) bool })
			if !ok || !bank.GroupsMLX4Prompt(shortMLX4ExpertRows) {
				return 0
			}
		}
		return groupedExpertRows - 1
	}
	rows := math.MaxInt
	for i := range d.blocks {
		w := d.blocks[i].moeBank
		if dense {
			gate, ok := d.blocks[i].wG.(quantLinear)
			if !ok || gate.float32Projection {
				return 0
			}
			w = gate.w
		}
		policy, ok := w.(interface{ ShortPromptSampleRows() int })
		if !ok {
			return 0
		}
		rows = min(rows, policy.ShortPromptSampleRows())
		if rows == 0 {
			return 0
		}
	}
	return rows
}

// Require a measured mapped gate in every layer. A mixed model
// must satisfy the largest minimum across all of its gates.
func (d *Decoder) llamaPromptMinRows() int {
	var first int
	for i := range d.blocks {
		gate, ok := d.blocks[i].wG.(quantLinear)
		if !ok || gate.float32Projection {
			return 0
		}
		policy, ok := gate.w.(interface{ LlamaPromptMinRows() int })
		if !ok {
			return 0
		}
		rows := policy.LlamaPromptMinRows()
		if rows == 0 {
			return 0
		}
		first = max(first, rows)
	}
	return first
}

// Crossing a token tile boundary for just the sampling row can cost
// as much as a separate decode. A draft can reuse the combined pass.
func (b *batchedMetalDecoder) predictPrompt(rows, pos int, drafting bool) bool {
	if b.denseSampleRows > 0 {
		// A two-row Granite prompt changed its greedy continuation.
		return rows >= 3 && rows <= b.denseSampleRows && !drafting && len(b.control) == 0
	}
	if b.llamaSampleMin > 0 {
		// At 32 rows these projections switch to binary16 operands.
		// An extra tile for one row can cost more than a decode.
		return pos == 0 && !drafting && rows >= b.llamaSampleMin && rows < 32 && rows%8 != 1 && len(b.control) == 0
	}
	if !drafting && b.sampleMLATile(rows, pos) {
		return true
	}
	// Dense Qwen3.5 and grouped MLX4 experts can continue the scan
	// at a cached position. Other routed formats require a fresh prompt.
	if !drafting && rows >= 2 && rows <= b.sampleRowLimit &&
		(pos == 0 || b.model.denseQwen35() || b.model.qwen35.mlx4Experts) {
		// Partial first tiles changed greedy decisions on routed MLX4.
		if b.model.qwen35.mlx4Experts && rows < 8 {
			return false
		}
		// Preserve the existing mapped short-tile crossovers for Q4_K.
		if b.shortPrefillTile > 0 && (rows == 33 || rows == 49) {
			return false
		}
		if b.model.denseQwen35() || b.model.qwen35.mlx4Experts {
			return b.mtp == nil && len(b.control) == 0
		}
		return true
	}
	// Include the sample when it fits in the same direct matrix tile.
	// At 128 rows narrow KV projections switch to expanded weights.
	if b.denseTile > 0 && !b.cacheWeights && !drafting && rows < 2*b.denseTile && rows%8 != 1 {
		return true
	}
	// For fresh mapped Qwen3 prompts, score the last row in the same
	// pass unless it starts another pair of eight-row tiles.
	if rows > 64 && rows <= 128 && pos == 0 && !drafting && b.qwen3PromptPeers() {
		return rows%16 != 1
	}
	if rows > b.shortPrefillTile {
		return false
	}
	// A trailing dot can score row 33 without another matrix tile.
	if rows == 33 && !drafting {
		return pos == 0 && b.qwen3PromptPeers()
	}
	// Qwen3.5 also breaks even at the 48-row boundary.
	return rows != 49 || b.model.qwen35 == nil
}

// Keep full and aligned batches on the wide matrix path. For a
// partial first prompt, short projections avoid expanding every weight.
func (b *batchedMetalDecoder) initialPrefillTile(rows int) int {
	if tile := b.shortPrefillTile; tile > 0 && rows > 2*tile && rows < metalBatchTile && rows%tile != 0 {
		return tile
	}
	return metalBatchTile
}

// promptInputs reuses the decode staging arrays while the decoder lock
// is held. Each row has a token and a pair of slot and position indices.
// Keep the full lengths for indexed writes by the next decode.
func (b *batchedMetalDecoder) promptInputs(rows int) ([]int, []uint32) {
	if len(b.tokens) < rows {
		b.tokens = make([]int, rows)
		b.states = make([]uint32, 2*rows)
	}
	return b.tokens[:0], b.states[:0]
}

type metalPrefillMode uint8

const (
	prefillCache metalPrefillMode = iota
	prefillArgmax
	prefillScores
)

// A sampled prefill returns one logit row from one complete tile.
// Recurrent prompts need the paged scan and must fit its scratch space.
func (b *batchedMetalDecoder) canPrefillScores(rows, pos int) bool {
	if rows > metalBatchTile {
		return b.sampleMLATile(rows, pos)
	}
	if rows < 2 {
		return false
	}
	q := b.model.qwen35
	return q == nil || b.paged != nil && b.mtp == nil && rows <= q.prefillRows
}

func (b *batchedMetalDecoder) prefill(active []gpudecode.BatchSequence, prompts [][]int32, mode metalPrefillMode, replay []int) ([]int32, gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.dropNextDecode()
	if err := b.selectSequences(active, len(prompts)); err != nil {
		return nil, nil, err
	}
	d := b.model
	if (mode == prefillScores || replay != nil) && (len(prompts) != 1 || !b.canPrefillScores(len(prompts[0]), b.active[0].length)) {
		return nil, nil, fmt.Errorf("nlp/gpu: unsupported Metal sampling tile")
	}
	if replay != nil {
		pos := b.active[0].length
		end := pos + len(prompts[0])
		if d.qwen35 == nil || len(replay) <= pos || len(replay) >= end ||
			mode != prefillCache && len(replay) != end-1 ||
			mode == prefillCache && (pos%metalKVPageTokens != 0 || len(replay)%metalKVPageTokens != 0) {
			return nil, nil, fmt.Errorf("nlp/gpu: invalid replay boundary")
		}
	}
	predict := mode != prefillCache
	oneRowPerSlot := true
	for i, prompt := range prompts {
		if len(prompt) == 0 || len(prompt) > d.maxLen-b.active[i].length {
			return nil, nil, fmt.Errorf("nlp/gpu: invalid Metal prefill length at row %d", i)
		}
		for j, token := range prompt {
			if !b.validInput(b.active[i], token, b.active[i].length+j) {
				return nil, nil, fmt.Errorf("nlp/gpu: Metal prefill token outside vocabulary at row %d", i)
			}
		}
		oneRowPerSlot = oneRowPerSlot && len(prompt) == 1 && b.active[i].mtp == nil
	}
	if b.paged != nil {
		for i, prompt := range prompts {
			b.paged.ends[i] = b.active[i].length + len(prompt)
		}
		if err := b.reservePaged(len(prompts)); err != nil {
			return nil, nil, err
		}
	}
	if oneRowPerSlot {
		for i, seq := range b.active[:len(prompts)] {
			b.tokens[i] = int(prompts[i][0])
			b.states[2*i], b.states[2*i+1] = b.cacheBase(seq), uint32(seq.length)
		}
		rows := len(prompts)
		if predict {
			next, err := b.decodePrepared(rows)
			return next, nil, err
		}
		if err := b.forward(b.tokens[:rows], b.states[:2*rows], nil, nil, nil, nil); err != nil {
			b.invalidateRecurrent(rows)
			return nil, nil, err
		}
		b.advance(rows)
		return nil, nil, nil
	}

	if d.qwen35 != nil && mode != prefillScores && replay == nil {
		next, err := b.prefillQwen35(prompts, predict)
		return next, nil, err
	}

	// Adjacent rows can share a
	// sequence slot but write distinct positions. Attention sees only the
	// prefix through the row's position after all new keys have been written.
	tile := metalBatchTile
	if !predict && replay == nil && len(prompts) == 1 && b.active[0].length == 0 {
		tile = b.initialPrefillTile(len(prompts[0]))
	}
	var selected []int
	var result []int32
	if predict {
		selected = make([]int, 0, len(active))
		if mode == prefillArgmax {
			result = make([]int32, len(active))
		}
	}
	seq, offset := 0, 0
	for seq < len(prompts) {
		first := seq
		if len(prompts) == 1 && d.mlaTileReconstructed {
			tile = d.prefillChunkRows(b.active[0].length+offset, len(prompts[0])-offset)
		} else if len(prompts) == 1 && b.mlaPrefillRows > metalBatchTile {
			pos := b.active[0].length + offset
			tile = b.mlaTile(len(prompts[0])-offset, pos)
		}
		tokens, states := b.promptInputs(tile)
		selected = selected[:0]
		for seq < len(prompts) && len(tokens) < tile {
			s := b.active[seq]
			base := b.cacheBase(s)
			count := min(tile-len(tokens), len(prompts[seq])-offset)
			for i, token := range prompts[seq][offset : offset+count] {
				tokens = append(tokens, int(token))
				states = append(states, base, uint32(s.length+offset+i))
			}
			offset += count
			if offset == len(prompts[seq]) {
				if predict {
					selected = append(selected, len(tokens)-1)
				}
				seq++
				offset = 0
			}
		}
		var logits buffer
		var owned *metalBatchLogits
		var err error
		if mode == prefillScores {
			owned, err = b.takeLogits(1)
			if err == nil {
				logits = owned.buf
			}
		} else if len(selected) != 0 {
			logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, len(selected), d.v)
		}
		if err != nil {
			return nil, nil, err
		}
		var spans []metalTokenSpan
		var snapshot growBuffer
		if d.qwen35 != nil {
			s := b.active[0]
			span := metalTokenSpan{rows: len(tokens), slot: s.slot, pos: s.length}
			if replay != nil && b.prefixes != nil && !s.slotOnlyCache() && s.maxSnapshots >= 0 {
				// A partial page replaces the slot's private snapshot. A
				// complete page can coexist with it if the budget permits.
				if len(replay)%metalKVPageTokens != 0 {
					b.prefixes[s.slot].prompt = nil
				}
				snapshot = s.promptState()
				if snapshot.b != nil {
					span.replay = &qwen35Replay{data: snapshot.b, rows: len(replay) - s.length}
				}
			}
			spans = []metalTokenSpan{span}
		}
		if err := b.forward(tokens, states, logits, selected, spans, nil); err != nil {
			if owned != nil {
				owned.buf.Release()
			}
			if snapshot.b != nil {
				b.releasePrefixState(snapshot)
			}
			b.invalidateRecurrent(len(prompts))
			return nil, nil, err
		}
		if snapshot.b != nil {
			kind := promptCheckpoint
			if mode == prefillCache {
				kind = sharedCheckpoint
			}
			b.publishReplay(b.active[0], replay, snapshot, kind)
		}
		if owned != nil {
			b.active[0].length += len(tokens)
			return nil, owned, nil
		}
		if len(selected) != 0 {
			if err := batchArgmax(logits, d.v, result[first:seq]); err != nil {
				b.invalidateRecurrent(len(prompts))
				return nil, nil, err
			}
		}
	}

	for i, prompt := range prompts {
		b.active[i].length += len(prompt)
	}
	return result, nil, nil
}

func (b *batchedMetalDecoder) selectSequences(active []gpudecode.BatchSequence, inputs int) error {
	if b.model == nil {
		return fmt.Errorf("nlp/gpu: Metal batch decoder is closed")
	}
	if len(active) != inputs || len(active) == 0 || len(active) > len(b.slots) {
		return fmt.Errorf("nlp/gpu: invalid Metal batch of %d sequences and %d inputs", len(active), inputs)
	}
	clear(b.seen)
	for row, handle := range active {
		s, ok := handle.(*metalBatchSequence)
		if !ok || s == nil || s.decoder != b || b.slots[s.slot] != s || b.seen[s.slot] {
			return fmt.Errorf("nlp/gpu: invalid or repeated Metal sequence at row %d", row)
		}
		b.seen[s.slot], b.active[row] = true, s
	}
	return nil
}

func (b *batchedMetalDecoder) prepare(active []gpudecode.BatchSequence, tokens []int32) error {
	if err := b.selectSequences(active, len(tokens)); err != nil {
		return err
	}
	d := b.model
	for row, token := range tokens {
		s := b.active[row]
		if token < 0 || int(token) >= d.v || s.length >= d.maxLen {
			return fmt.Errorf("nlp/gpu: Metal batch row %d outside token or position limits", row)
		}
		b.tokens[row] = int(token)
		b.states[2*row], b.states[2*row+1] = b.cacheBase(s), uint32(s.length)
	}
	if b.paged != nil {
		for i, seq := range b.active[:len(active)] {
			b.paged.ends[i] = seq.length + 1
		}
		return b.reservePaged(len(active))
	}
	return nil
}

func (b *batchedMetalDecoder) advance(rows int) {
	for _, seq := range b.active[:rows] {
		seq.length++
		seq.mtp = nil
	}
}

// A failed recurrent batch may have advanced GPU state without producing
// logits. Releasing its slots prevents a retry from consuming that state.
func (b *batchedMetalDecoder) invalidateRecurrent(rows int) {
	if b.model.qwen35 == nil {
		return
	}
	b.dropNextDecode()
	for _, seq := range b.active[:rows] {
		b.dropSequence(seq)
	}
	b.dropFolded()
}

func (b *batchedMetalDecoder) dropSequence(seq *metalBatchSequence) {
	b.dropSlotPrefix(seq.slot)
	if b.paged != nil {
		b.paged.trim(seq.slot, 0)
	}
	seq.releaseShiftState()
	b.slots[seq.slot] = nil
}

func (b *batchedMetalDecoder) dropNextDecode() {
	b.dropAhead()
	if b.nextDecode != nil {
		b.nextDecode.Free()
	}
	b.nextDecode = nil
}

func (b *batchedMetalDecoder) forwardDecode(rows int, logits buffer, profile recorder) error {
	d := b.model
	if profile == nil && (!d.ops.asyncEncode || b.drafting(rows) || rows > 1 && b.paged == nil) {
		return b.forward(b.tokens[:rows], b.states[:2*rows], logits, nil, nil, nil)
	}
	states := b.states[:2*rows]
	if b.nextDecode != nil && (profile != nil || !slices.Equal(b.nextStates, states)) {
		b.dropNextDecode()
	}
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	if err := firstErr(b.uploadInputs(b.tokens[:rows], b.states[:2*rows]), b.uploadNGrams(b.tokens[:rows], states)); err != nil {
		return err
	}

	r := b.nextDecode
	b.nextDecode = nil
	if r == nil {
		// A live sequence's adapter mix cannot change after its first token.
		// A staged step therefore already has the right masks. On a miss,
		// select the current mix before recording either step.
		if b.lora != nil {
			if err := b.uploadLoRA(states); err != nil {
				return err
			}
		}
		if profile != nil {
			r = profile
			err = b.recordHidden(r, rows, states, true, nil, nil, nil)
		} else {
			r, err = b.encodeHidden(rows, states, true, nil, nil, nil)
		}
		if err != nil {
			return err
		}
	}
	if profile == nil {
		defer r.Free()
	}
	// Bind the output only when the caller is known. Decode reuses the
	// resident row, while Logits returns a separate caller-owned buffer.
	if err := d.recordLogits(r, logits, rows); err != nil {
		return err
	}
	if profile != nil {
		return r.Finish()
	}
	if err := r.Commit(); err != nil {
		return err
	}

	b.stageNextDecode(states)
	if err := r.Wait(); err != nil {
		b.dropNextDecode()
		return err
	}
	return nil
}

// stageNextDecode records work for the same ordered batch while the GPU
// executes this step. Recording does not reserve pages. The next call
// reserves KV and publishes the mapping before committing the recorder.
func (b *batchedMetalDecoder) stageNextDecode(states []uint32) {
	b.nextStates = append(b.nextStates[:0], states...)
	for i := 1; i < len(states); i += 2 {
		next := int(states[i]) + 1
		// A new latent page can change both the table and the bound slabs.
		// The fallback also needs the host page list while recording.
		if next >= b.model.maxLen || b.model.mlaCompact && b.paged != nil && next%metalKVPageTokens == 0 {
			return
		}
		b.nextStates[i] = uint32(next)
	}
	if r, err := b.encodeHidden(len(states)/2, b.nextStates, true, nil, nil, nil); err == nil {
		b.nextDecode = r
	}
}

func (b *batchedMetalDecoder) forward(tokens []int, states []uint32, logits buffer, selected []int, spans []metalTokenSpan, capture buffer) error {
	b.dropNextDecode()
	d, rows := b.model, len(tokens)
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	if err := firstErr(b.uploadInputs(tokens, states), b.uploadNGrams(tokens, states)); err != nil {
		return err
	}
	if b.lora != nil {
		if err := b.uploadLoRA(states[:2*rows]); err != nil {
			return err
		}
	}
	started := time.Now()
	r, err := b.encodeHidden(rows, states, logits != nil, selected, spans, capture)
	if err != nil {
		return err
	}
	defer r.Free()
	if logits != nil {
		if selected != nil {
			rows = len(selected)
		}
		if err := d.recordLogits(r, logits, rows); err != nil {
			return err
		}
	}
	b.recording = time.Since(started)
	return r.Finish()
}

func (b *batchedMetalDecoder) uploadInputs(tokens []int, states []uint32) error {
	return b.uploadInputsTo(tokens, states, b.model.dx.b)
}

func (b *batchedMetalDecoder) uploadInputsTo(tokens []int, states []uint32, dst buffer) error {
	// The GPU reads the shared page table at execution time. Refresh it
	// even on a staged decode, after the previous step has completed.
	if b.paged != nil && b.paged.dirty {
		if err := b.paged.table.UploadF32(b.paged.tableHost); err != nil {
			return err
		}
		b.paged.dirty = false
	}
	d := b.model
	host := d.batchEmbedHost(len(tokens))
	if err := b.gatherInputs(host, tokens, states); err != nil {
		return err
	}
	return dst.UploadF32(host)
}

func (b *batchedMetalDecoder) encodeHidden(rows int, states []uint32, predict bool, selected []int, spans []metalTokenSpan, capture buffer) (recorder, error) {
	d := b.model
	acquire := d.ops.newDecodeRecorder
	// A lone Qwen3.5 row can overlap projections even when more slots
	// are reserved. Wider batches share scratch across projections.
	if acquire == nil || d.qwen35 != nil && len(b.slots) > 1 && rows > 1 {
		acquire = d.ops.newRecorder
	}
	r, err := acquire()
	if err != nil {
		return nil, err
	}
	if err := b.recordHidden(r, rows, states, predict, selected, spans, capture); err != nil {
		r.Free()
		return nil, err
	}
	return r, nil
}

func (b *batchedMetalDecoder) recordHidden(r recorder, rows int, states []uint32, predict bool, selected []int, spans []metalTokenSpan, capture buffer) error {
	d := b.model
	attention, ok := r.(metalBatchAttention)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks batched binary16 attention")
	}
	cacheOnly := !predict && capture == nil
	if d.mla {
		var outputs []int
		if capture == nil {
			outputs = selected
		}
		if err := b.recordMLALayers(r, states, cacheOnly, outputs); err != nil {
			return err
		}
	} else if d.qwen35 != nil && d.qwen35.qwen4 != nil {
		if capture != nil {
			return fmt.Errorf("nlp/gpu: Qwen4 has no embedded draft")
		}
		return b.recordQwen4Layers(r, rows, states, spans, selected, cacheOnly)
	} else if d.qwen35 != nil {
		if err := b.recordQwen35Layers(r, attention, rows, states, spans, selected, cacheOnly); err != nil {
			return err
		}
		if selected != nil {
			rows, selected = len(selected), nil
		}
	} else {
		tiledPrefill := false
		// The Metal backend checks each candidate span against the head
		// width, cache layout, prefix length and attention window.
		const tileTail = 2 * (16 - 1)
		for i := tileTail; i < len(states); i += 2 {
			if states[i] == states[i-tileTail] && states[i+1] == states[i-tileTail+1]+tileTail/2 {
				tiledPrefill = true
				break
			}
		}
		for i, layer := range d.blocks {
			var gather []int
			if i == len(d.blocks)-1 {
				// Mixed steps put decode rows first. All rows still write
				// KV, but only the leading rows need the final projections.
				if cacheOnly {
					rows = 0
				} else if capture == nil && len(selected) > 0 {
					if leadingRows(selected) {
						rows, selected = len(selected), nil
					} else if projections := b.promptProjectionRows(rows, len(selected)); projections < rows {
						// Prompt ends are scattered. Gather them after
						// attention but before the final projections.
						rows, gather, selected = projections, selected, nil
					}
				}
			}
			if err := b.recordLayer(r, attention, i, layer, rows, states, tiledPrefill, gather); err != nil {
				return err
			}
			if len(gather) > 0 {
				rows = len(gather)
			}
			if rows > 0 {
				if err := b.recordControl(r, i, rows); err != nil {
					return err
				}
			}
		}
	}
	if capture != nil {
		if err := r.Blit(d.dx.b, 0, capture, 0, rows*d.d); err != nil {
			return err
		}
	}
	if !predict {
		return nil
	}
	input := d.dx.b
	if selected != nil {
		input, rows = d.mo.b, len(selected)
		for dst, src := range selected {
			if err := r.Blit(d.dx.b, src*d.d, input, dst*d.d, d.d); err != nil {
				return err
			}
		}
	}
	if err := d.norm(r, input, d.gFinal.b, d.bFinalBeta(), d.xn.b, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	return nil
}

// Keep the same matrix kernel family as the full batch. Short prompts
// use eight-row tiles. Larger aligned prompts can shrink to the first
// row-major product. At 512 rows some weights switch to expanded GEMM.
func (b *batchedMetalDecoder) promptProjectionRows(rows, selected int) int {
	tile := b.denseTile
	if tile == 0 || b.cacheWeights || rows < 32 || selected == 0 || selected > rows/8 {
		return rows
	}
	if rows < 2*tile {
		return (selected + 7) &^ 7
	}
	if rows < metalBatchTile && rows%tile == 0 {
		return 2 * tile
	}
	return rows
}

func leadingRows(selected []int) bool {
	for i, row := range selected {
		if row != i {
			return false
		}
	}
	return true
}

func (b *batchedMetalDecoder) recordLayer(r recorder, attention metalBatchAttention, index int, layer block, outputRows int, states []uint32, tiledPrefill bool, gather []int) error {
	rows := len(states) / 2
	var adapters loraLayer
	if b.lora != nil && b.lora.active {
		adapters = b.lora.layers[index]
	}
	d := b.model
	if err := d.recordAttnNorm(r, layer, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	q, k, v := d.q.b, d.k.b, d.v_.b
	qStride, kvStride, kOff, vOff := d.qDim, d.kvDim, 0, 0
	projection := layer.wqkv
	if projection == nil && rows >= layer.minMixedQKVRows &&
		(layer.maxMixedQKVRows == 0 || rows <= layer.maxMixedQKVRows) {
		projection = layer.wqkvPrefill
	}
	if projection != nil {
		if err := d.recordQKVProjWith(r, projection, layer.qkvBias, rows); err != nil {
			return err
		}
		q, k, v = d.qkv.b, d.qkv.b, d.qkv.b
		qStride = d.qDim + 2*d.kvDim
		kvStride, kOff, vOff = qStride, d.qDim, d.qDim+d.kvDim
		if adapters.qkv.active() {
			if err := b.recordLoRA(r, adapters.qkv, d.xn.b, rows, q); err != nil {
				return err
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
		}
		if err := d.recordQKNorm(r, layer, rows, qStride); err != nil {
			return err
		}
	} else if adapters.qkv.active() {
		if err := b.recordLoRAQKV(r, adapters.qkv, layer, rows); err != nil {
			return err
		}
	} else if err := d.recordSeparateQKV(r, layer, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if b.paged != nil {
		// With no logits or hidden-state capture, the last layer only
		// needs its KV writes. Keep the same projections, adapters, and
		// normalization as a predicting batch.
		if outputRows == 0 {
			if appendKV, ok := b.paged.appender(r); ok {
				return appendKV(k, v, d.rotaryInverseFor(layer), b.paged.table, b.paged.slabs[index], states,
					d.kvH, d.dk, d.rotaryDim, kvStride, kOff, vOff, b.paged.stride, d.posDiv, d.rotaryGain, layer.ropeInterleaved)
			}
		}
		paged, err := b.paged.attention(r)
		if err != nil {
			return err
		}
		attendRows := outputRows
		if attendRows == 0 || len(gather) != 0 {
			attendRows = rows
		}
		if err := paged(q, k, v, d.rotaryInverseFor(layer), d.attn.b, b.paged.table, b.paged.slabs[index], states,
			attendRows, d.h, d.kvH, d.dk, d.rotaryDim, qStride, kvStride, kOff, vOff, b.paged.stride, layer.attentionWindow, d.posDiv, d.scale, d.rotaryGain, layer.ropeInterleaved, tiledPrefill); err != nil {
			return err
		}
	} else if err := attention.RecordBatchedAttentionF16KV(q, k, v, d.rotaryInverseFor(layer), layer.kC, layer.vC, d.attn.b, states,
		d.h, d.kvH, d.dk, d.rotaryDim, qStride, kvStride, kOff, vOff, layer.attentionWindow, d.posDiv, d.scale, d.rotaryGain, layer.ropeInterleaved, tiledPrefill); err != nil {
		return err
	}

	if outputRows == 0 {
		return nil
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	// Prefill selects prompt ends in increasing order. Each move goes
	// left, so it cannot overwrite an input needed by a later move.
	for dst, src := range gather {
		if src == dst {
			continue
		}
		if err := firstErr(
			r.Blit(d.attn.b, src*d.qDim, d.attn.b, dst*d.qDim, d.qDim),
			r.Blit(d.dx.b, src*d.d, d.dx.b, dst*d.d, d.d),
		); err != nil {
			return err
		}
	}
	// Keep the same residual addition order across layers in an adapted
	// batch, even when an individual projection has no active adapters.
	if b.lora != nil && b.lora.active {
		return b.recordLoRAFFN(r, adapters, layer, outputRows)
	}
	if err := d.recordAttentionFFN(r, nil, layer, outputRows); err != nil {
		return err
	}
	return recordBarrier(r)
}

// takeLogits transfers the decoder's scratch to the caller. A second
// request while the first result is live must get a different buffer.
// The caller holds b.mu until the forward pass has finished.
func (b *batchedMetalDecoder) takeLogits(rows int) (*metalBatchLogits, error) {
	d := b.model
	if _, err := d.fullLogits.ensure(&d.ops, rows*d.v); err != nil {
		return nil, err
	}
	storage := d.fullLogits
	d.fullLogits = growBuffer{}
	return &metalBatchLogits{buf: storage.b, capacity: storage.n, owner: b, rows: rows, cols: d.v}, nil
}

type metalBatchLogits struct {
	owner      *batchedMetalDecoder
	capacity   int
	buf        buffer
	rows, cols int
}

func (l *metalBatchLogits) Rows() int { return l.rows }
func (l *metalBatchLogits) Cols() int { return l.cols }
func (l *metalBatchLogits) DownloadF32(dst []float32) error {
	if l.buf == nil || len(dst) != l.rows*l.cols {
		return fmt.Errorf("nlp/gpu: invalid Metal batch logits download")
	}
	return l.buf.DownloadF32(dst)
}
func (l *metalBatchLogits) ToHost() (*tensor.Tensor, error) {
	t := tensor.New(tensor.F32, tensor.Shape{l.rows, l.cols})
	if err := l.DownloadF32(t.Storage().F32()); err != nil {
		return nil, err
	}
	return t, nil
}
func (l *metalBatchLogits) Free() {
	if l.buf == nil {
		return
	}
	buf := l.buf
	l.buf = nil
	if b := l.owner; b != nil {
		l.owner = nil
		b.mu.Lock()
		defer b.mu.Unlock()
		// Close can precede Free. Keep at most one spare across greedy
		// and sampled requests, even when results return out of order.
		if d := b.model; d != nil && d.fullLogits.n < l.capacity {
			d.fullLogits.release()
			d.fullLogits = growBuffer{b: buf, n: l.capacity}
			return
		}
	}
	buf.Release()
}
