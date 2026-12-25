//go:build darwin && cgo

package metal

import "testing"

// Each row's groups move their 32 code bytes to the front of the row and
// their 4 parameter bytes behind all codes, in group order; rows stay put.
func TestMLX4RowLayout(t *testing.T) {
	for _, k := range []int{64, 192, 256} {
		groups, rows := k/64, 3
		src := make([]byte, rows*groups*36)
		for i := range src {
			src[i] = byte(i*7 + i/36)
		}
		got := mlx4RowLayout(src, k)
		if len(got) != len(src) {
			t.Fatalf("k=%d: %d bytes, want %d", k, len(got), len(src))
		}
		for r := range rows {
			row := r * groups * 36
			for g := range groups {
				block := src[row+g*36:]
				for j := range 32 {
					if got[row+32*g+j] != block[4+j] {
						t.Fatalf("k=%d row %d group %d: code byte %d moved wrongly", k, r, g, j)
					}
				}
				for j := range 4 {
					if got[row+32*groups+4*g+j] != block[j] {
						t.Fatalf("k=%d row %d group %d: parameter byte %d moved wrongly", k, r, g, j)
					}
				}
			}
		}
	}
}
