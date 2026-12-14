package gpu

import "testing"

func TestMetalKVLayoutUsesBoundedExtentsAndPackedAddresses(t *testing.T) {
	// Two 256-wide KV heads and 16 attention layers use 1 MiB per page.
	const pageBytes = 1 << 20
	cfg := metalBatchConfig{pagedTokens: 600 * metalKVPageTokens}
	layout, err := cfg.poolLayout(2, 256, 16)
	if err != nil {
		t.Fatal(err)
	}
	if layout.pages != 600 || layout.seed != 64 || layout.extent != 256 || layout.reserved != 600*pageBytes ||
		layout.extent*pageBytes != metalKVExtentBytes {
		t.Fatalf("unexpected layout %+v", layout)
	}
	for _, tc := range []struct{ id, want uint32 }{
		{0, 0}, {63, 63}, {64, 1 << 16}, {319, 1<<16 | 255}, {320, 2 << 16}, {599, 3<<16 | 23},
	} {
		if got := layout.shaderPage(tc.id); got != tc.want {
			t.Errorf("page %d address %08x, want %08x", tc.id, got, tc.want)
		}
	}
}
