//go:build !arm64 || purego

package classic

func newManhattanSearch(_ [][]float64, _ knnConfig) knnSearch { return nil }

// Portable codes are seven bits. The high bit prevents borrows between
// bytes and records whether the difference is nonnegative. Negate the
// negative lanes modulo 128, then sum adjacent bytes into uint16 lanes.
func manhattanWord(a, b uint64) uint64 {
	const high = 0x8080808080808080
	const even = 0x00ff00ff00ff00ff
	diff := (a | high) - b
	neg := (^diff & high) >> 7
	v := ((diff &^ high) ^ (neg * 127)) + neg
	return (v & even) + ((v >> 8) & even)
}

func manhattanTiles(codes []byte, order []int, d int, limit uint64) func(int, int, []uint64) {
	stride := (d + 7) / 8
	tiles := (len(order) + knnTile - 1) / knnTile
	packed := make([]uint64, tiles*knnTile*stride)
	inverse := make([]int, len(order))
	for k, i := range order {
		inverse[i] = k
		for j, b := range codes[i*d : (i+1)*d] {
			packed[k*stride+j/8] |= uint64(b) << uint(8*(j%8))
		}
	}
	return func(i, start int, masks []uint64) {
		off := inverse[i] * stride
		q := packed[off : off+stride]
		rows := packed[start*knnTile*stride:]
		for t := range masks {
			var mask uint64
			for k := range knnTile {
				var sum uint64
				row := rows[:stride]
				for j, v := range q {
					sum += manhattanWord(v, row[j])
				}
				// At most 256*127 in all four lanes combined.
				if (sum*0x0001000100010001)>>48 <= limit {
					mask |= 1 << uint(4*k)
				}
				rows = rows[stride:]
			}
			masks[t] = mask
		}
	}
}
