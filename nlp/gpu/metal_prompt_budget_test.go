package gpu

import "testing"

func TestPromptCacheCountsPhysicalPages(t *testing.T) {
	const pageBytes = 1024
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 4, extent: 4, pageBytes: pageBytes},
		stride: 2, pages: make([][]uint32, 3), tableHost: make([]float32, 6),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(4)
	b := &batchedMetalDecoder{paged: p, prefixes: make([]metalSlotPrefix, 3), slots: make([]*metalBatchSequence, 3)}
	shared := b.takePagedPage()
	for i := range b.slots {
		p.appendPage(i, shared)
		p.appendPage(i, b.takePagedPage())
		b.prefixes[i].used = uint64(i + 1)
	}
	// The first two slots are live. Only the third slot's private page
	// counts even though its first page has three references.
	b.slots[0], b.slots[1] = &metalBatchSequence{}, &metalBatchSequence{}
	b.trimPromptCache(pageBytes)
	if len(p.free) != 0 {
		t.Fatal("charged a live shared page")
	}
	b.trimPromptCache(pageBytes - 1)
	if len(p.free) != 1 || p.refs[shared] != 2 || len(p.pages[2]) != 0 {
		t.Fatalf("idle eviction changed live pages: %v, refs %v", p.pages, p.refs)
	}
	b.slots[0], b.slots[1] = nil, nil
	b.trimPromptCache(3 * pageBytes)
	if len(p.free) != 1 {
		t.Fatal("counted an idle shared page twice")
	}
	b.trimPromptCache(2 * pageBytes)
	if len(p.pages[0]) != 0 || len(p.pages[1]) != 2 || p.refs[shared] != 1 {
		t.Fatalf("wrong slot reclaimed: %v", p.pages)
	}
	b.trimPromptCache(0)
	if len(p.free) != 4 {
		t.Fatalf("retained pages: %v", p.pages)
	}
}

func TestPromptCacheEvictsCheckpointWithIdlePage(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 3, seed: 3, extent: 3, pageBytes: 1024}, stride: 2,
		pages: make([][]uint32, 1), tableHost: make([]float32, 2), byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(3)
	b := &batchedMetalDecoder{paged: p, slots: make([]*metalBatchSequence, 1)}
	p.appendPage(0, b.takePagedPage())
	p.appendPage(0, b.takePagedPage())
	entry := p.publishPrefix(&metalBatchSequence{}, make([]int, 64))
	buf := &gptStorageBuffer{n: 16}
	entry.state = growBuffer{b: buf, n: 16}
	entry.checkpoint = p.states.PushBack(entry)
	b.checkpointBytes = 64
	p.trim(0, 0)
	b.trimPromptCache(2048 + 64)
	if p.idle.Len() != 2 {
		t.Fatal("exact fit evicted a page")
	}
	b.trimPromptCache(2048)
	if p.idle.Len() != 1 || len(p.free) != 2 || p.states.Len() != 0 || b.checkpointBytes != 0 || buf.releases != 1 {
		t.Fatalf("stale cache state: idle %d, free %d, bytes %d, releases %d", p.idle.Len(), len(p.free), b.checkpointBytes, buf.releases)
	}
	if ids, _ := p.matchPrefix(make([]int, 64), false, ""); len(ids) != 1 {
		t.Fatalf("prefix has %d pages after tail eviction", len(ids))
	}
}

func TestContiguousPromptCacheBudget(t *testing.T) {
	// Fixed KV survives eviction. Only the extra snapshots can be freed.
	b := &batchedMetalDecoder{model: &Decoder{}, slots: make([]*metalBatchSequence, 3), prefixes: make([]metalSlotPrefix, 3)}
	state := func() growBuffer {
		b.checkpointBytes += 64
		return growBuffer{b: &gptStorageBuffer{n: 16}, n: 16}
	}
	for i := range b.prefixes {
		b.prefixes[i] = metalSlotPrefix{live: []int{1, 2, 3}, used: uint64(i), prompt: []int{1, 2}, state: state(), lora: "a"}
	}
	b.prefixes[0].blocks = []metalBlockCheckpoint{{length: 1, state: state()}}
	b.slots[2] = &metalBatchSequence{}
	b.trimPromptCache(3 * 64)
	if b.checkpointBytes != 4*64 {
		t.Fatal("charged a live slot")
	}
	b.trimPromptCache(3*64 - 1)
	if b.checkpointBytes != 3*64 || len(b.prefixes[0].blocks) != 0 || b.prefixes[0].state.b == nil {
		t.Fatal("expected only the oldest block to be evicted")
	}
	b.trimPromptCache(64)
	if b.checkpointBytes != 2*64 || b.prefixes[0].state.b != nil || b.prefixes[0].prompt != nil || b.prefixes[1].state.b == nil {
		t.Fatal("wrong idle snapshot evicted")
	}
	for _, p := range b.prefixes {
		if len(p.live) != 3 || p.lora != "a" {
			t.Fatal("eviction invalidated fixed slot state")
		}
	}
	b.trimPromptCache(0)
	if b.checkpointBytes != 64 || b.prefixes[0].live != nil || b.prefixes[1].live != nil || b.prefixes[2].state.b == nil || b.prefixes[2].live == nil {
		t.Fatal("disabled reuse must clear only idle slots")
	}
}

func TestPromptCacheRejectsInvalidLimits(t *testing.T) {
	for _, cfg := range []BatchSchedulerConfig{{PromptCacheBytes: -2}, {PromptCacheBytes: -1, MaxCheckpoints: -2}} {
		if s, err := NewBatchScheduler(&schedulerTestDecoder{slots: 1}, cfg); err == nil {
			s.Close()
			t.Fatalf("accepted invalid limits: %+v", cfg)
		}
	}
}

func TestSlotOnlyReclaimsIdlePagesBeforeGrowth(t *testing.T) {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 4, seed: 2, extent: 2, pageBytes: 1024},
		stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(2)
	b := &batchedMetalDecoder{model: &Decoder{}, paged: p, slotOnly: true, slots: make([]*metalBatchSequence, 2), prefixes: make([]metalSlotPrefix, 2)}
	shared := b.takePagedPage()
	p.appendPage(0, shared)
	p.appendPage(1, shared)
	p.appendPage(0, b.takePagedPage())
	b.prefixes[0].live = make([]int, 64)
	b.slots[1] = &metalBatchSequence{decoder: b, slot: 1, length: 32}
	if err := b.preparePagedSpace(1); err != nil {
		t.Fatal(err)
	}
	if len(p.refs) != 2 || len(p.free) != 1 || p.refs[shared] != 1 || len(p.pages[1]) != 1 || len(b.prefixes[0].live) != 0 {
		t.Fatalf("pages %v, refs %v, free %v", p.pages, p.refs, p.free)
	}
}

func idleSlotCacheFixture() *batchedMetalDecoder {
	p := &metalPagedKV{
		layout: metalKVLayout{pages: 3, seed: 3, extent: 3, pageBytes: 1024},
		stride: 2, pages: make([][]uint32, 2), tableHost: make([]float32, 4),
		byHash: make(map[metalKVHash]*metalCachedPage),
	}
	p.addPages(3)
	return &batchedMetalDecoder{
		model: &Decoder{}, paged: p, slots: make([]*metalBatchSequence, 2),
		prefixes: make([]metalSlotPrefix, 2),
	}
}

func TestIdleSlotCacheAdmission(t *testing.T) {
	for _, cacheIdle := range []bool{false, true} {
		b := idleSlotCacheFixture()
		p := b.paged
		cfg := BatchSchedulerConfig{PromptCacheBytes: 512, CacheIdleSlots: &cacheIdle}
		first := &metalBatchSequence{decoder: b, slot: 0, length: 32}
		b.slots[0] = first
		first.setPromptLimits(&cfg)
		p.appendPage(0, b.takePagedPage())
		first.RememberConsumed(make([]int, 32))
		first.Release()
		if len(p.pages[0]) != 1 || len(p.byHash) != 0 {
			t.Fatal("lost slot before selection or indexed an oversized page")
		}
		next := &metalBatchSequence{decoder: b, slot: 1}
		b.slots[1] = next
		next.setPromptLimits(&cfg)
		if (len(p.pages[0]) == 0) != cacheIdle {
			t.Fatalf("cache idle %v: pages %v", cacheIdle, p.pages)
		}
	}
}

func TestIdleSlotCacheTrimsSnapshots(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	state := func() growBuffer {
		b.checkpointBytes += 64
		return growBuffer{b: &gptStorageBuffer{n: 16}, n: 16}
	}
	var entries [2]*metalCachedPage
	for i := range entries {
		p.appendPage(i, b.takePagedPage())
		entries[i] = p.publishPrefix(&metalBatchSequence{slot: i}, append([]int{i}, make([]int, 31)...))
		entries[i].state = state()
		entries[i].checkpoint = p.states.PushBack(entries[i])
	}
	b.slots[0] = &metalBatchSequence{decoder: b}
	b.prefixes[1].state = state()
	b.trimPagedPrompts(1, true)
	if b.checkpointBytes != 64 || entries[0].state.b == nil || entries[1].state.b != nil || b.prefixes[1].state.b != nil || len(p.pages[1]) != 1 {
		t.Fatalf("snapshot trim damaged slot KV or live state: %d bytes, pages %v", b.checkpointBytes, p.pages)
	}
}

func TestReplayBudgetFollowsKVCommit(t *testing.T) {
	const size = 64 << 20
	b := idleSlotCacheFixture()
	p := b.paged
	p.layout = metalKVLayout{pages: 7, seed: 3, extent: 2, pageBytes: size}
	b.shareReplayKV = true
	b.replayBudget = 8 * size
	b.checkpointBytes = b.replayBudget
	if got := b.replayLimit(len(p.refs)); got != 8*size {
		t.Fatalf("initial limit %d", got)
	}
	b.slots = make([]*metalBatchSequence, 8)
	b.prefixes = make([]metalSlotPrefix, 8)
	newState := func() growBuffer { return growBuffer{b: &gptStorageBuffer{}, n: size / 4} }
	for i := range b.slots {
		b.slots[i] = &metalBatchSequence{decoder: b, slot: i, length: 7}
	}
	// One pinned shift, one idle private replay, two page checkpoints
	// and four active private replays. Only the shift must survive.
	b.slots[0].shiftState = metalBlockCheckpoint{length: 7, state: newState()}
	pinned := b.slots[0].shiftState.state.b.(*gptStorageBuffer)
	b.slots[1] = nil
	b.prefixes[1] = metalSlotPrefix{live: []int{1, 2}, state: newState(), prompt: []int{1}}
	for i := 2; i < 4; i++ {
		p.installCheckpoint(&metalCachedPage{}, i, promptCheckpoint, newState())
	}
	for i := 4; i < 8; i++ {
		b.prefixes[i] = metalSlotPrefix{state: newState(), prompt: []int{1}}
	}
	// Verify the cap before the allocator sees the first buffer of each slab.
	p.slabs = [][]buffer{{&gptStorageBuffer{}, &gptStorageBuffer{}}}
	p.alloc = func(n, part int) (buffer, error) {
		if got, want := b.checkpointBytes, b.replayLimit(len(p.refs)+2); got != want {
			t.Fatalf("allocated KV before trimming: %d bytes, want %d", got, want)
		}
		return &gptStorageBuffer{}, nil
	}
	if err := b.preparePagedSpace(4); err != nil {
		t.Fatal(err)
	}
	if len(p.refs) != 5 || b.checkpointBytes != 6*size || len(b.prefixes[1].live) != 2 || p.states.Len() != 1 {
		t.Fatal("wrong first reclamation")
	}
	if b.canGrowReplays(size) {
		t.Fatal("credited free pages in a committed slab")
	}
	if err := b.preparePagedSpace(6); err != nil {
		t.Fatal(err)
	}
	if len(p.refs) != 7 || p.states.Len() != 0 || b.checkpointBytes != metalPrefixCheckpointBytes || pinned.releases != 0 {
		t.Fatal("wrong final reclamation")
	}
	for i, seq := range b.slots {
		if seq != nil && seq.length != 7 {
			t.Fatalf("rewound slot %d", i)
		}
	}
}

func TestReplayLimitAccountsForPartialSlab(t *testing.T) {
	b := idleSlotCacheFixture()
	b.replayBudget = 2 * metalPrefixCheckpointBytes
	b.paged.layout = metalKVLayout{pages: 5, seed: 3, extent: 4, pageBytes: 1 << 20}
	if b.replayLimit(5) != b.replayBudget {
		t.Fatal("separate replay budget shrank")
	}
	b.shareReplayKV = true
	if got := b.replayLimit(3); got != metalPrefixCheckpointBytes+2<<20 {
		t.Fatalf("limit %d", got)
	}
	b.checkpointBytes = metalPrefixCheckpointBytes + 1
	if err := b.preparePagedSpace(4); err == nil || len(b.paged.refs) != 3 {
		t.Fatal("grew over non-reclaimable storage")
	}
}

func TestShiftStateCannotBorrowKV(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 2048, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.shareReplayKV = true
	b.replayBudget = 2 * metalPrefixCheckpointBytes
	b.paged.layout.pages = 1 << 20
	b.checkpointBytes = metalPrefixCheckpointBytes
	b.slots = make([]*metalBatchSequence, 3)
	for i := range b.slots {
		b.slots[i] = &metalBatchSequence{decoder: b, slot: i, length: 32}
		if i < 2 {
			b.slots[i].shiftState.state = growBuffer{b: &gptStorageBuffer{}, n: int(b.snapshotBytes() / 4)}
		}
	}
	b.slots[2].rememberShiftState()
	if b.slots[2].shiftState.state.b != nil || b.checkpointBytes != metalPrefixCheckpointBytes {
		t.Fatal("allocated non-reclaimable shift state from uncommitted pages")
	}
}

func TestMidpointsYieldBeforePromptReplays(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1024, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.slots = make([]*metalBatchSequence, 8)
	b.prefixes = make([]metalSlotPrefix, 8)
	one := int64(len(b.slots)) * b.snapshotBytes()
	for _, invalid := range []int64{one*3 - 1, one * 4} {
		b.ConfigurePromptReplays(invalid, true)
		if b.replayBudget != 0 {
			t.Fatal("accepted invalid midpoint budget")
		}
	}
	b.ConfigurePromptReplays(3*one, true)
	if b.replayDepth != 3 {
		t.Fatal("missing midpoint allowance")
	}
	size := int(b.snapshotBytes())
	state := func() growBuffer { return growBuffer{b: &gptStorageBuffer{}, n: size / 4} }
	b.prefixes[0].state = state()
	tail, mid := &metalCachedPage{}, &metalCachedPage{}
	b.paged.installCheckpoint(tail, 1, tailCheckpoint, state())
	b.paged.installCheckpoint(mid, 1, midpointCheckpoint, state())
	b.checkpointBytes = 3 * size
	if !b.reclaimReplayBytes(2*size) || b.checkpointBytes != 2*size || mid.state.b != nil || tail.state.b == nil || b.prefixes[0].state.b == nil {
		t.Fatal("failed to reclaim midpoint before other snapshots")
	}
}
