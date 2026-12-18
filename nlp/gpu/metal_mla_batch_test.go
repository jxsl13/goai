package gpu

import "testing"

func TestMLAWindowPadding(t *testing.T) {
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
		if got := mlaWindowPadding(tc.pos, tc.rows); got != tc.want {
			t.Errorf("position %d, rows %d: padding %d, want %d", tc.pos, tc.rows, got, tc.want)
		}
	}
}
