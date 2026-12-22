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
