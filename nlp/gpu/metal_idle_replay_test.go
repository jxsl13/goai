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
