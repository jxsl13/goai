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
