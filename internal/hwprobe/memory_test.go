package hwprobe

import "testing"

func TestReclaimableBytesCountsFileCache(t *testing.T) {
	const page = 16384
	const gib = 1 << 30
	physical := uint64(32 * gib)
	pages := func(g float64) uint64 { return uint64(g * gib / page) }
	cases := []struct {
		name string
		vm   vmPages
		want float64 // GiB
	}{
		// A model file was just read: 18 GiB of cache are active, so the
		// free/inactive/purgeable bound alone sees only 3 GiB.
		{"active file cache", vmPages{pageSize: page, free: pages(1), inactive: pages(2), wired: pages(4),
			compressor: pages(1), anonymous: pages(6), fileBacked: pages(19)}, 21},
		// Inactive application memory counts as before.
		{"inactive anonymous", vmPages{pageSize: page, free: pages(2), inactive: pages(10), purgeable: pages(1),
			wired: pages(6), compressor: pages(2), anonymous: pages(20), fileBacked: pages(2)}, 13},
		// Purgeable memory is not application memory.
		{"purgeable", vmPages{pageSize: page, free: pages(1), purgeable: pages(4), wired: pages(4),
			anonymous: pages(12), fileBacked: pages(14)}, 20},
		{"saturates", vmPages{pageSize: page, free: pages(40), wired: pages(50)}, 32},
	}
	for _, tc := range cases {
		got, ok := reclaimableBytes(physical, tc.vm)
		if !ok || float64(got)/gib != tc.want {
			t.Errorf("%s: got %.2f GiB (ok %v), want %.2f", tc.name, float64(got)/gib, ok, tc.want)
		}
	}
	if _, ok := reclaimableBytes(physical, vmPages{}); ok {
		t.Error("zero page size was accepted")
	}
}
