package gpu

import "testing"

func TestOldestCheckpointKeepsShared(t *testing.T) {
	const s, p = sharedCheckpoint, periodicCheckpoint
	for _, tc := range []struct {
		kinds  []checkpointKind // least recently used first
		owners []int
		slot   int
		want   int
	}{
		{[]checkpointKind{s, p, p}, []int{0, 0, 0}, -1, 1},
		{[]checkpointKind{s, p}, []int{0, 0}, -1, 1},
		{[]checkpointKind{p, s, s, p}, []int{0, 0, 0, 0}, -1, 0},
		{[]checkpointKind{p, s, s}, []int{0, 0, 0}, -1, 1}, // more than half
		{[]checkpointKind{s}, []int{0}, -1, 0},
		{[]checkpointKind{p, s, p, p}, []int{0, 1, 1, 0}, 1, 2},
		{[]checkpointKind{p, s, p}, []int{0, 1, 0}, 1, 1},
	} {
		pool := new(metalPagedKV)
		var entries []*metalCachedPage
		for i, kind := range tc.kinds {
			entry := &metalCachedPage{}
			pool.installCheckpoint(entry, tc.owners[i], kind, growBuffer{})
			entries = append(entries, entry)
		}
		if got := pool.oldestCheckpoint(tc.slot); got != entries[tc.want] {
			t.Errorf("%+v: wrong checkpoint", tc)
		}
	}
}

func TestShortCheckpointPressure(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.checkpointBytes = metalPrefixCheckpointBytes
	s := &metalBatchSequence{decoder: b, slot: 0, maxSnapshots: 2}
	add := func(slot int, short bool, kind checkpointKind) *metalCachedPage {
		p := &metalCachedPage{short: short}
		b.paged.installCheckpoint(p, slot, kind, growBuffer{b: &gptStorageBuffer{}, n: int(b.snapshotBytes() / 4)})
		return p
	}
	long := add(0, false, tailCheckpoint)
	shared := add(0, true, sharedCheckpoint)
	if s.canSaveShortCheckpoint() {
		t.Fatal("evicted a long or shared checkpoint")
	}
	shared.kind = tailCheckpoint
	if !b.paged.reuseCheckpoint(shared, branchCheckpoint) {
		t.Fatal("missed the existing tail")
	}
	if s.canSaveShortCheckpoint() {
		t.Fatal("selected a queued branch")
	}
	shared.kind = sharedCheckpoint
	other := add(1, true, promptCheckpoint)
	if s.canSaveShortCheckpoint() {
		t.Fatal("borrowed capacity from a different slot at the per-slot limit")
	}
	s.maxSnapshots = 0
	if !s.canSaveShortCheckpoint() {
		t.Fatal("missed a recyclable short checkpoint")
	}
	want := other.state
	if got := b.allocatePrefixState(); got != want || other.state.b != nil {
		t.Fatal("did not recycle the short checkpoint")
	}
	if long.state.b == nil || shared.state.b == nil || b.checkpointBytes != metalPrefixCheckpointBytes {
		t.Fatal("displaced a protected entry or changed accounting")
	}
	s.maxSnapshots = 3
	own := add(0, true, tailCheckpoint)
	own.kind = branchCheckpoint // promoted on a hit
	want = own.state
	if !s.canSaveShortCheckpoint() || s.promptState() != want {
		t.Fatal("did not recycle within the owning slot")
	}
	b.checkpointBytes -= int(b.snapshotBytes())
	if !s.canSaveShortCheckpoint() {
		t.Fatal("missed spare capacity")
	}
	s.cacheBytes = int64(b.checkpointBytes)
	if s.canSaveShortCheckpoint() {
		t.Fatal("exceeded request byte limit")
	}
}

func TestIdleShortPromptRecycling(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.checkpointBytes = metalPrefixCheckpointBytes
	active := &metalBatchSequence{decoder: b, slot: 0}
	b.slots[0] = active
	for i := range b.prefixes {
		b.prefixes[i] = metalSlotPrefix{prompt: make([]int, 64), state: growBuffer{b: &gptStorageBuffer{}, n: int(b.snapshotBytes() / 4)}}
	}
	idle := &b.prefixes[1]
	idle.prompt = make([]int, metalBatchTile/2)
	if active.canSaveShortCheckpoint() {
		t.Fatal("selected a live or long private state")
	}
	idle.prompt = idle.prompt[:len(idle.prompt)-1]
	if !active.canSaveShortCheckpoint() {
		t.Fatal("missed the idle short state")
	}
	want := idle.state
	if got := b.allocatePrefixState(); got != want || idle.state.b != nil || idle.prompt != nil {
		t.Fatal("failed to transfer idle state")
	}
	if b.prefixes[0].state.b == nil || b.checkpointBytes != metalPrefixCheckpointBytes {
		t.Fatal("changed the active state or total allocation")
	}
}

func TestIdlePromptBeforeActiveReplay(t *testing.T) {
	b := idleSlotCacheFixture()
	b.model.qwen35 = &qwen35Decoder{valueHeads: 1, taps: 1}
	b.model.blocks = []block{{dnet: &deltaNetBlock{}}}
	b.checkpointBytes = metalPrefixCheckpointBytes
	b.slots[0] = &metalBatchSequence{decoder: b, slot: 0}
	buf := func() growBuffer { return growBuffer{b: &gptStorageBuffer{}, n: int(b.snapshotBytes() / 4)} }
	active, idle := buf(), buf()
	b.prefixes[0] = metalSlotPrefix{state: active, prompt: make([]int, 511)}
	p := b.paged
	parent := p.rootHash
	var page *metalCachedPage
	for i := 1; i <= 8; i++ {
		key := metalKVHash{byte(i)}
		page = &metalCachedPage{key: key, parent: parent}
		p.byHash[key] = page
		parent = key
	}
	p.installCheckpoint(page, 1, promptCheckpoint, idle)
	if p.idlePromptBefore(511) != nil {
		t.Fatal("selected a referenced page")
	}
	page.idle = p.idle.PushBack(page)
	if p.idlePromptBefore(256) != nil {
		t.Fatal("selected equal-length prompt")
	}
	page.queued = true
	if p.idlePromptBefore(511) != nil {
		t.Fatal("selected queued prompt")
	}
	page.queued = false
	page.kind = sharedCheckpoint
	if p.idlePromptBefore(511) != nil {
		t.Fatal("selected shared header")
	}
	page.kind = promptCheckpoint
	if got := b.allocatePrefixState(); got != idle || page.state.b != nil || b.prefixes[0].state != active {
		t.Fatal("did not preserve the longer active replay")
	}
	if b.checkpointBytes != metalPrefixCheckpointBytes {
		t.Fatal("snapshot transfer changed allocation")
	}
}

func TestDetachedReplay(t *testing.T) {
	b := idleSlotCacheFixture()
	p := b.paged
	add := func(kind checkpointKind) *metalCachedPage {
		e := &metalCachedPage{}
		p.installCheckpoint(e, 0, kind, growBuffer{b: &gptStorageBuffer{}, n: 1})
		e.idle = p.idle.PushBack(e)
		return e
	}
	add(sharedCheckpoint)
	add(branchCheckpoint)
	promoted := add(tailCheckpoint)
	p.reuseCheckpoint(promoted, branchCheckpoint)
	if b.replayVictim() != nil {
		t.Fatal("changed the ordinary eviction policy")
	}
	b.replayDepth = 2
	if b.replayVictim() != nil {
		t.Fatal("selected queued or shared checkpoint")
	}
	promoted.queued = false
	if b.replayVictim() != promoted {
		t.Fatal("missed detached branch without a queue dependency")
	}
	p.idle.Remove(promoted.idle)
	promoted.idle = nil
	if b.replayVictim() != nil {
		t.Fatal("selected checkpoint with a live page")
	}
}

func TestReplayVictimKeepsOneStopPerOwner(t *testing.T) {
	b := idleSlotCacheFixture()
	b.slots = make([]*metalBatchSequence, 16)
	p := b.paged
	add := func(owner int, kind checkpointKind) *metalCachedPage {
		e := &metalCachedPage{}
		p.installCheckpoint(e, owner, kind, growBuffer{b: &gptStorageBuffer{}, n: 1})
		return e
	}
	first := add(15, periodicCheckpoint)
	other := add(0, tailCheckpoint)
	add(15, sharedCheckpoint)
	add(15, branchCheckpoint)
	add(15, promptCheckpoint)
	b.replayDepth = 2
	if b.replayVictim() != nil {
		t.Fatal("counted protected states or another owner's stop")
	}
	last := add(15, tailCheckpoint)
	add(0, tailCheckpoint)
	if b.replayVictim() != first {
		t.Fatal("did not select the oldest surplus stop")
	}
	p.states.MoveToBack(first.checkpoint)
	if b.replayVictim() != other {
		t.Fatal("ignored recency change")
	}
	last.idle = p.idle.PushBack(last)
	if b.replayVictim() != last {
		t.Fatal("did not prefer a detached page")
	}
	last.queued = true
	if b.replayVictim() != other {
		t.Fatal("selected a queued page")
	}
	b.replayDepth = 1
	if b.replayVictim() != nil {
		t.Fatal("changed the single-state policy")
	}
}

func TestMidpointCoversEarlierStop(t *testing.T) {
	b := idleSlotCacheFixture()
	b.replayDepth = 3
	p := b.paged
	early, mid, late := &metalCachedPage{}, &metalCachedPage{}, &metalCachedPage{}
	p.installCheckpoint(early, 0, periodicCheckpoint, growBuffer{})
	p.installCheckpoint(mid, 1, midpointCheckpoint, growBuffer{})
	if b.replayVictim() != nil {
		t.Fatal("midpoint covered an unrelated slot")
	}
	mid.owner = 0
	if b.replayVictim() != early {
		t.Fatal("did not recycle the stop preceding a midpoint")
	}
	p.takeCheckpoint(early)
	p.installCheckpoint(late, 0, tailCheckpoint, growBuffer{})
	if b.replayVictim() != nil {
		t.Fatal("lost the protected midpoint or last stop")
	}
}

func TestMidpointPrefersSpareSlot(t *testing.T) {
	b := idleSlotCacheFixture()
	b.slotSimilarity = new(float32(0.1))
	b.prefixes[0] = metalSlotPrefix{live: []int{1, 2, 3}, used: 1}
	b.prefixes[1] = metalSlotPrefix{parked: metalPrefixDigest{length: 512}, used: 2}
	check := func(token, want int) {
		t.Helper()
		got, _ := b.preferredPromptSlot([]int{token, 4}, 1, "")
		if got != want {
			t.Fatalf("first token %d picked slot %d, want %d", token, got, want)
		}
	}
	b.replayDepth = 2
	check(9, 0)
	b.replayDepth = 3
	check(9, 1)
	check(1, 0)
	b.paged.byHash[b.prefixes[1].parked.key] = &metalCachedPage{kind: sharedCheckpoint}
	check(9, 0)
}
