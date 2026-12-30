//go:build !purego

package classic

import "testing"

func TestKNNL1Masks(t *testing.T) {
	for _, d := range []int{1, 2, 7, 8, 63, 255, 256} {
		var masks [3]uint64
		codes, q := make([]byte, len(masks)*16*d), make([]byte, d)
		var sums [48]int
		for j := range q {
			q[j] = byte((j % 2) * 255)
			for i := range sums {
				diff := (i*17 + j*31) % 256
				if i%16 == 0 {
					diff = 255
				}
				if i%16 == 15 {
					diff = 0
				}
				sums[i] += diff
				codes[(i/16*d+j)*16+i%16] = q[j] ^ byte(diff)
			}
		}
		for _, limit := range sums {
			knnL1Masks(&masks[0], &codes[0], &q[0], d, len(masks), uint64(limit))
			for i, v := range sums {
				got := masks[i/16] >> (i % 16 * 4) & 15
				if v <= limit && got != 15 || v > limit && got != 0 {
					t.Fatalf("d=%d lane=%d sum=%d limit=%d nibble=%x", d, i, v, limit, got)
				}
			}
		}
	}
}
