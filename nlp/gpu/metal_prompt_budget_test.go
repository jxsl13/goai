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
	// Two binary16 caches, 64 channels each.
	d := &Decoder{kvDim: 64, kvStorage: kvF16, blocks: []block{{kC: &gptStorageBuffer{}}, {dnet: &deltaNetBlock{}}}}
	b := &batchedMetalDecoder{model: d, slots: make([]*metalBatchSequence, 3), prefixes: make([]metalSlotPrefix, 3)}
	for i := range b.prefixes {
		b.prefixes[i] = metalSlotPrefix{live: make([]int, 32), used: uint64(i)}
	}
	b.slots[2] = &metalBatchSequence{}
	b.trimPromptCache(2 * 32 * 64 * 4)
	if len(b.prefixes[0].live) != 32 {
		t.Fatal("charged a live slot or a recurrent-only layer")
	}
	b.trimPromptCache(32 * 64 * 4)
	if b.prefixes[0].live != nil || b.prefixes[1].live == nil {
		t.Fatal("wrong contiguous slot evicted")
	}
	b.trimPromptCache(0)
	if b.prefixes[1].live != nil || b.prefixes[2].live == nil {
		t.Fatal("zero budget changed a live slot or kept an idle slot")
	}
	d.kvStorage = kvQ8
	if got := d.promptKVBytes(32); got != 64*68 {
		t.Fatalf("Q8 bytes = %d", got)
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
