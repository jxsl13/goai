package gpu

import "testing"

func TestIdleReplaySlot(t *testing.T) {
	b := idleSlotCacheFixture()
	// One buffer fits the budget. The second slot can hold a live copy.
	b.model.qwen35 = &qwen35Decoder{valueHeads: 3072, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	s := &metalBatchSequence{decoder: b}
	b.slots[0] = s
	b.prefixes[0].used = 2
	b.checkpointBytes = int(b.snapshotBytes())
	check := func(want int) {
		t.Helper()
		if got := s.idleReplaySlot(s.length, nil); got != want {
			t.Fatalf("slot %d, want %d", got, want)
		}
	}
	check(1)
	b.model.nExperts = 256
	check(-1)
	b.model.qwen35.mlx4Experts = true
	b.model.blocks[0].moeBank = tailBank{}
	check(-1)
	b.model.blocks[0].moeBank = tailBank{grouped: true}
	check(1)
	b.model.nExperts = 0
	b.model.qwen35.mlx4Experts = false
	free := b.paged.free
	b.paged.free = nil
	s.length = metalKVPageTokens - 2
	check(-1)
	s.length++
	check(1)
	s.length = 0
	b.paged.free = free
	reserved := []metalTokenSpan{{replay: &qwen35Replay{idleSlot: 1}}}
	if s.idleReplaySlot(s.length, reserved) != -1 {
		t.Fatal("assigned the same destination twice")
	}
	b.slots[1] = &metalBatchSequence{decoder: b, slot: 1}
	check(-1)
	b.slots[1] = nil
	for _, p := range []metalSlotPrefix{
		{live: make([]int, metalBatchTile/2)},
		{used: 3},
		{state: growBuffer{b: &gptStorageBuffer{}}},
		{blocks: []metalBlockCheckpoint{{}}},
		{parked: metalPrefixDigest{length: 32}},
	} {
		b.prefixes[1] = p
		check(-1)
	}
	// A continuation may have advanced one page past a comparable
	// prompt. Keep it when the incoming scan is substantially shorter.
	s.length = metalBatchTile / 2
	b.prefixes[1] = metalSlotPrefix{live: make([]int, s.length+metalKVPageTokens+1), used: 1}
	check(-1)
	b.prefixes[1].live = b.prefixes[1].live[:s.length+metalKVPageTokens]
	check(1)
	s.length = 0
	check(-1)
	b.prefixes[1] = metalSlotPrefix{live: []int{1, 2}, used: 1}
	check(1)
	s.cacheBytes = b.snapshotBytes()
	check(-1)
	s.cacheBytes = 0
	s.maxSnapshots = -1
	check(-1)
	s.maxSnapshots = 0
	b.slotSimilarity = new(float32)
	check(-1)
	b.slotSimilarity = nil
	b.checkpointBytes = 0
	check(-1)
}

func TestIdleReplayBehindLongerHistory(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{}
	b.slotSimilarity = new(float32(.1))
	b.prefixes[0].live = []int{1, 2, 3, 4, 5, 6}
	b.prefixes[1] = metalSlotPrefix{idleReplay: true, live: []int{1, 2, 3}}
	prompt := []int{1, 2, 3, 4, 7, 8}
	check := func(want, match int) {
		t.Helper()
		got, n := b.preferredPromptSlot(prompt, len(prompt)-1, "")
		if got != want || n != match {
			t.Fatalf("slot %d, match %d, want slot %d", got, n, want)
		}
	}
	check(1, 3)
	b.prefixes[0].prompt = prompt[:4]
	check(0, 4)
	b.prefixes[0].prompt = nil
	b.slotSimilarity = new(float32(.5))
	check(0, 4)
}

// Two extensions arrive with a third client's private replay still
// resident. Model a full pool with a single large snapshot.
func warmReplayFixture(slots int) (*batchedMetalDecoder, []metalTokenSpan, growBuffer) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 3072, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.slots = make([]*metalBatchSequence, slots)
	b.prefixes = make([]metalSlotPrefix, slots)
	b.paged.pages = make([][]uint32, slots)
	b.paged.free = nil
	b.checkpointBytes = int(b.snapshotBytes())
	state := growBuffer{b: &gptStorageBuffer{}, n: b.checkpointBytes / 4}
	b.prefixes[2] = metalSlotPrefix{live: []int{1, 2}, prompt: []int{1}, state: state}
	spans := make([]metalTokenSpan, 2)
	for i := range spans {
		b.slots[i] = &metalBatchSequence{decoder: b, slot: i, length: 30}
		b.active = append(b.active, b.slots[i])
		spans[i] = metalTokenSpan{slot: i, pos: 30, rows: 2}
	}
	return b, spans, state
}

func TestWarmBatchPreservesWaitingReplay(t *testing.T) {
	b, spans, state := warmReplayFixture(5)
	b.prepareBatchReplays(spans)
	if b.prefixes[2].state != state || len(b.prefixes[2].prompt) != 1 {
		t.Fatal("evicted waiting prompt despite two idle destinations")
	}
	for i, span := range spans {
		if span.replay == nil || span.replay.data != nil || span.replay.idleSlot != 3+i {
			t.Fatalf("span %d got replay %+v", i, span.replay)
		}
	}
}

func TestWarmReplayPlanFallback(t *testing.T) {
	b, spans, state := warmReplayFixture(4)
	b.prefixes[3] = metalSlotPrefix{live: []int{3, 4}}
	if b.planBatchReplays(spans, true) || len(b.prefixes[3].live) != 2 || b.prefixes[2].state != state {
		t.Fatal("incomplete trial claimed storage")
	}
	b.prepareBatchReplays(spans)
	if spans[0].replay == nil || spans[0].replay.data != nil || spans[1].replay == nil || spans[1].replay.data != state.b {
		t.Fatal("did not rebuild destinations after recycling the first buffer")
	}
}

func TestIdleReplayVictimPriority(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 3072, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.checkpointBytes = int(b.snapshotBytes())
	s := &metalBatchSequence{decoder: b}
	b.slots = []*metalBatchSequence{s, nil, nil}
	b.prefixes = []metalSlotPrefix{{used: 3}, {idleReplay: true, used: 1}, {used: 2, live: []int{3}}}
	if got := s.idleReplaySlot(7, nil); got != 2 {
		t.Fatalf("discarded replay before continuation, selected %d", got)
	}
	b.prefixes[2].used = 4
	if got := s.idleReplaySlot(7, nil); got != 1 {
		t.Fatalf("discarded a newer history, selected %d", got)
	}
}

func TestPlannedReplayGrowth(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1024, taps: 1, mlx4Experts: true}
	b.model.nExperts = 256
	b.model.blocks = []block{{dnet: &deltaNetBlock{}, moeBank: tailBank{grouped: true}}}
	b.slots = make([]*metalBatchSequence, 8)
	size := int(b.snapshotBytes())
	b.checkpointBytes = metalPrefixCheckpointBytes
	for i := range b.slots {
		b.slots[i] = &metalBatchSequence{decoder: b, slot: i}
	}
	if b.canGrowReplays(size) {
		t.Fatal("grew without a planner reservation")
	}
	b.SetPromptReplayBudget(int64(size*8 - 1))
	if b.canGrowReplays(size) {
		t.Fatal("accepted a mismatched model reservation")
	}
	b.SetPromptReplayBudget(int64(size * 8))
	if !b.canGrowReplays(size) {
		t.Fatal("missed budget at full concurrency")
	}
	b.paged.growthPaused = func() bool { return true }
	if b.canGrowReplays(size) {
		t.Fatal("grew under memory pressure")
	}
	b.paged.growthPaused = nil
	b.checkpointBytes = 8 * size
	if b.canGrowReplays(size) {
		t.Fatal("exceeded planned bytes")
	}
	b.checkpointBytes = metalPrefixCheckpointBytes
	clear(b.slots[4:])
	if b.canGrowReplays(size) {
		t.Fatal("grew while ordinary buffers cover all streams")
	}
}

func TestStaggeredReplayGrowth(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1024, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.slots = make([]*metalBatchSequence, 8)
	b.prefixes = make([]metalSlotPrefix, 8)
	size := int(b.snapshotBytes())
	b.paged.layout.pages = 8
	b.paged.layout.pageBytes = int64(size)
	b.ConfigurePromptReplays(int64(8*size), true)
	s := &metalBatchSequence{decoder: b, slot: 0}
	b.slots[0] = s
	state := func() growBuffer { return growBuffer{b: &gptStorageBuffer{}, n: size / 4} }
	for i := 1; i <= 3; i++ {
		b.prefixes[i] = metalSlotPrefix{live: []int{i, 1}, prompt: []int{i}, state: state()}
	}
	page := &metalCachedPage{}
	b.paged.installCheckpoint(page, 4, promptCheckpoint, state())
	b.checkpointBytes = 4 * size
	if !b.canGrowReplays(size) || s.idleReplaySlot(127, nil) != -1 {
		t.Fatal("displaced a history despite available replay storage")
	}
	page.kind = periodicCheckpoint
	if b.canGrowReplays(size) {
		t.Fatal("counted an intermediate checkpoint as a completed prompt")
	}
	page.kind = promptCheckpoint
	b.prefixes[1].prompt = nil
	if b.canGrowReplays(size) {
		t.Fatal("counted an invalidated snapshot")
	}
	b.prefixes[1].prompt = []int{1}
	b.paged.growthPaused = func() bool { return true }
	if b.canGrowReplays(size) || s.idleReplaySlot(127, nil) < 0 {
		t.Fatal("lost idle fallback under pressure")
	}
	b.prefixes[0].state = state()
	b.checkpointBytes += size
	if s.idleReplaySlot(128, nil) != -1 {
		t.Fatal("parked an aligned replay instead of reusing its private buffer")
	}
}

// One spare KV page and an idle slot suffice for the incoming
// prompt. Do not spend either on the live decode row.
func TestLiveMLXReplayPlan(t *testing.T) {
	for _, warm := range []bool{false, true} {
		b, spans, state := warmReplayFixture(5)
		b.prefixes[0] = b.prefixes[2]
		b.prefixes[2] = metalSlotPrefix{}
		b.paged.free = []uint32{0}
		spans[0].rows = 1
		spans[1].start = 1
		if !warm {
			spans[1].pos = 0
		}
		b.prepareBatchReplays(spans)
		if spans[0].replay != nil || b.prefixes[0].state != state || len(b.prefixes[0].prompt) != 1 {
			t.Fatalf("warm %t: lost live snapshot", warm)
		}
		if r := spans[1].replay; r == nil || r.data != nil || r.idleSlot != 2 || r.rows != 1 {
			t.Fatalf("warm %t: replay %+v", warm, r)
		}
		batch, err := b.qwen35SpanBatch(spans)
		if err != nil {
			t.Fatal(err)
		}
		if len(batch.prefix) != 1 || batch.prefix[0] != [4]uint32{1, 1, 1, uint32(spans[1].pos)} ||
			len(batch.tail) != 2 || batch.tail[0] != spans[0].fields() || batch.tail[1] != [4]uint32{2, 1, 1, uint32(spans[1].pos + 1)} {
			t.Fatalf("prefix %v, tail %v", batch.prefix, batch.tail)
		}
	}
}

func TestLiveMLXReplayFallback(t *testing.T) {
	b, spans, state := warmReplayFixture(4)
	spans[0].rows = 1
	spans[1].start, spans[1].pos = 1, 0
	b.active[1].length = 0
	// No spare KV page. Recycling the idle history must supply the
	// incoming prompt, never a zero-row snapshot of the active stream.
	b.prepareBatchReplays(spans)
	if spans[0].replay != nil || spans[1].replay == nil || spans[1].replay.data != state.b ||
		spans[1].replay.rows != 1 || b.prefixes[2].state.b != nil {
		t.Fatalf("unexpected replay targets: %v, %v", spans[0].replay, spans[1].replay)
	}
}
