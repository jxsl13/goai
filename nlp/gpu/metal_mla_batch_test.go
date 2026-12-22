package gpu

import "testing"

func TestMLAWindowPadding(t *testing.T) {
	var d Decoder
	for _, tc := range []struct{ pos, rows, want int }{
		{512, 8, 0}, // split decode
		{0, 17, 7},  // stay below the 32-row MPS threshold
		{0, 127, 1},
		{0, 512, 0},
		{512, 87, 9}, // 600-token prompt, with the last token reserved for sampling
		{512, 88, 8},
		{512, 96, 0},
		{512, 97, 15},
		{16384, 31, 1},
	} {
		if got := d.mlaWindowPadding(nil, tc.pos, tc.rows); got != tc.want {
			t.Errorf("position %d, rows %d: padding %d, want %d", tc.pos, tc.rows, got, tc.want)
		}
	}
}

func TestPagedMLABatch(t *testing.T) {
	for _, tc := range []struct {
		states []uint32
		want   bool
	}{
		{[]uint32{2, 17, 0, 7}, true},
		{[]uint32{1, 8191, 1, 8192}, false},
		{[]uint32{1, 8192, 1, 8193}, true},
		{[]uint32{1, 8192, 1, 8194}, false},
		{[]uint32{1, 8192, 1, 8193, 0, 17}, false},
	} {
		if got := pagedMLABatch(tc.states); got != tc.want {
			t.Fatalf("states %v: got %v, want %v", tc.states, got, tc.want)
		}
	}
	states := make([]uint32, 18)
	for i := range 9 {
		states[2*i+1] = 65536 + uint32(i)
	}
	if !pagedMLABatch(states[:16]) || pagedMLABatch(states) {
		t.Fatal("eight-row append boundary")
	}
}

func TestMLANativeTailPadding(t *testing.T) {
	d := Decoder{mlaStreamPrefill: true}
	for _, tc := range []struct{ pos, rows, want int }{{65526, 9, 1}, {65527, 9, 0}, {65528, 9, 0}, {65536, 17, 0}, {131071, 31, 0}} {
		if got := d.mlaWindowPadding(nil, tc.pos, tc.rows); got != tc.want {
			t.Fatalf("pos %d rows %d: padding %d, want %d", tc.pos, tc.rows, got, tc.want)
		}
	}
	d.fastCachedAttention = true
	if got := d.mlaWindowPadding(nil, 65536, 9); got != 7 {
		t.Fatalf("fast attention padding %d, want 7", got)
	}
}

type mlaNativeProductsProbe struct {
	mlaLatentRecorder
	available bool
}

func (p mlaNativeProductsProbe) NativeMLAFullKeys(rows, keys int) bool {
	return p.available && (rows == 17 && keys == 8209 || keys >= 34816 && keys <= 65536)
}

func TestMLAFullKeyPadding(t *testing.T) {
	for _, tc := range []struct {
		keys, rows, want int
		available, fast  bool
	}{
		{8209, 17, 0, true, false}, {8209, 16, 15, true, false},
		{8209, 17, 15, false, false}, {8209, 17, 15, true, true},
		{34815, 9, 1, true, false}, {34816, 9, 0, true, false},
		{34817, 9, 0, true, false}, {34817, 9, 15, false, false}, {34817, 9, 15, true, true},
		{65521, 9, 0, true, false}, {65521, 9, 15, false, false}, {65537, 9, 0, false, false},
	} {
		d := Decoder{mlaStreamPrefill: true, fastCachedAttention: tc.fast}
		mla := mlaNativeProductsProbe{available: tc.available}
		if got := d.mlaWindowPadding(mla, tc.keys-tc.rows, tc.rows); got != tc.want {
			t.Fatalf("keys %d rows %d available %t fast %t: padding %d, want %d", tc.keys, tc.rows, tc.available, tc.fast, got, tc.want)
		}
	}
}

func TestDirectLongMLATile(t *testing.T) {
	d := Decoder{
		d: 2048, maxLen: 70000, fastCachedAttention: true, mlaStreamPrefill: true,
		blocks: make([]block, mlaDirectCompactBlocks+1),
	}
	d.blocks[1].moeBank = new(residualScratchQWeight)
	for _, tc := range []struct {
		pos, rows int
		want      bool
	}{
		{30720, 2048, false}, {30721, 2048, true}, {31744, 1024, false}, {31745, 1024, true},
		{32767, 2048, true}, {32768, 512, false}, {32768, 1024, true},
		{32769, 2047, false}, {32769, 2048, true}, {63488, 2048, true},
		{63489, 2048, false}, {64512, 1024, true}, {64513, 1024, false},
	} {
		if got := d.directLongMLATile(tc.pos, tc.rows); got != tc.want {
			t.Errorf("at %d with %d rows: got %t, want %t", tc.pos, tc.rows, got, tc.want)
		}
	}
	d.SetFastCachedAttention(false)
	if d.directLongMLATile(32768, 2048) {
		t.Fatal("exact mode selected streamed attention")
	}
	d.SetFastCachedAttention(true)
	d.hostExperts = new(hostExperts)
	if d.directLongMLATile(32768, 2048) {
		t.Fatal("host experts selected the resident schedule")
	}
	d.hostExperts = nil
	d.blocks = d.blocks[:mlaDirectCompactBlocks]
	if d.directLongMLATile(32768, 2048) {
		t.Fatal("no later block can use this schedule")
	}
}

func TestDirectPrefillRows(t *testing.T) {
	d := Decoder{fastCachedAttention: true, mlaStreamPrefill: true, maxLen: 70000, d: 2048, blocks: make([]block, mlaDirectCompactBlocks+1)}
	d.blocks[1].moeBank = new(residualScratchQWeight)
	for _, tc := range []struct{ pos, remaining, want int }{
		{0, 1025, 1025}, {0, 2047, 2047}, {0, 2049, 2048}, {2048, 1023, 1023},
		{2048, 1025, 1024}, {2048, 2047, 2047}, {4096, 4094, 2048},
		{6144, 2046, 1024}, {7168, 1022, 512}, {7680, 510, 510},
		{32768, 2047, 1024}, {64512, 2048, 1024}, {65536, 2048, 2048},
	} {
		if got := d.prefillChunkRows(tc.pos, tc.remaining); got != tc.want {
			t.Errorf("position %d, remaining %d: got %d, want %d", tc.pos, tc.remaining, got, tc.want)
		}
	}
	d.SetFastCachedAttention(false)
	for _, tc := range []struct{ rows, want int }{
		{511, 511}, {512, 512}, {513, 513}, {2047, 2047}, {2048, 2048},
		{2049, 1024}, {2560, 1024}, {3071, 1024}, {3072, 2048}, {6144, 2048},
	} {
		if got := d.prefillChunkRows(4096, tc.rows); got != tc.want {
			t.Errorf("exact prefill with %d rows: got %d, want %d", tc.rows, got, tc.want)
		}
	}
	d.mlaStreamPrefill = false
	if got := d.prefillChunkRows(4096, 4094); got != 4094 {
		t.Errorf("ordinary decoder selected %d rows", got)
	}
}

func TestReconstructedPrefillRows(t *testing.T) {
	d := Decoder{mlaTileReconstructed: true}
	for _, fast := range []bool{false, true} {
		d.SetFastCachedAttention(fast)
		for _, tc := range []struct{ remaining, want int }{{2048, 2048}, {2049, 1024}, {3071, 1024}, {3072, 2048}, {6144, 2048}} {
			if got := d.prefillChunkRows(4096, tc.remaining); got != tc.want {
				t.Errorf("fast=%t remaining=%d: got %d rows, want %d", fast, tc.remaining, got, tc.want)
			}
		}
	}
}

func TestMLAPromptCacheMatchesColdTiles(t *testing.T) {
	d := Decoder{mlaStreamPrefill: true, mlaScoreBytes: 8 << 20}
	for _, tc := range []struct {
		name                               string
		before, after, common, valid, want int
	}{
		{"repeat", 6144, 6144, 6144, 6144, 6144},
		{"off-grid fork", 6144, 6350, 4200, 6144, 4096},
		{"shorter final needs scores", 6144, 4096, 4096, 6144, 2048},
		{"ragged predecessor", 4097, 6144, 4097, 4097, 2048},
		{"complete previous final", 2048, 4096, 2048, 2048, 2048},
		{"different first tile", 6144, 2049, 2049, 6144, 0},
		{"rewritten second tile", 6144, 6144, 6144, 3000, 2048},
		{"rewritten first tile", 6144, 6144, 6144, 17, 0},
		{"unrelated", 6144, 6144, 0, 6144, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := mlaPromptCache{tokens: make([]int, tc.before), valid: tc.valid, logits: []float32{1}, scoreBytes: d.mlaScoreBytes}
			next := make([]int, tc.after)
			if tc.common < min(tc.before, tc.after) {
				next[tc.common] = 1
			}
			if got := p.match(&d, next, false); got != tc.want {
				t.Fatalf("matched %d rows, want %d", got, tc.want)
			}
			p.scoreBytes = 0
			if got := p.match(&d, next, false); got != 0 {
				t.Fatalf("matched %d rows after workspace change", got)
			}
		})
	}
}

func TestMLAPromptCacheUnscoredTiles(t *testing.T) {
	d := Decoder{mlaTileReconstructed: true}
	tokens := make([]int, 6144)
	p := mlaPromptCache{tokens: tokens, valid: len(tokens)}
	for _, tc := range []struct {
		rows, scoredHit, kvHit int
	}{{6144, 4096, 6144}, {4096, 2048, 4096}, {2049, 0, 0}} {
		if pos := p.match(&d, tokens[:tc.rows], false); pos != tc.scoredHit {
			t.Errorf("%d rows for scores: hit %d want %d", tc.rows, pos, tc.scoredHit)
		}
		if pos := p.match(&d, tokens[:tc.rows], true); pos != tc.kvHit {
			t.Errorf("%d cache-only rows: hit %d want %d", tc.rows, pos, tc.kvHit)
		}
	}
	p.logits = []float32{1}
	if pos := p.match(&d, tokens, true); pos != 4096 {
		t.Fatalf("cache-only after scored final: hit %d want 4096", pos)
	}
}
