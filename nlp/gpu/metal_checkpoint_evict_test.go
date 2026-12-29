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
