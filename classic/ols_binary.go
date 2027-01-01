package classic

import (
	"math"
	"math/bits"
	"runtime"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

// Transpose a 64 by 64 tile in place. Each exchange swaps one bit of
// the row index with the corresponding bit of the column index.
func transposeOLS(tile *[64]uint64) {
	mask := uint64(0x00000000ffffffff)
	for shift := 32; shift > 0; {
		for i := 0; i < 64; i = (i + 1 + shift) &^ shift {
			diff := (tile[i]>>shift ^ tile[i+shift]) & mask
			tile[i] ^= diff << shift
			tile[i+shift] ^= diff
		}
		shift >>= 1
		mask ^= mask << shift
	}
}

func olsColumns(x [][]float64, y []float64, d int) []uint64 {
	if !maybeBinaryRows(x) {
		return nil
	}
	for _, v := range y {
		if !(math.Abs(v) < math.Inf(1)) {
			return nil
		}
	}
	words := (len(x) + 63) / 64
	width := (d + 63) / 64
	pitch := (words + 7) &^ 7 // Pad each column for eight-word vector loads.
	columns := make([]uint64, d*pitch)
	var invalid atomic.Bool
	// Reuse a single tile of packed rows per worker. Assign entire
	// eight-word groups to one worker to keep adjacent writes local.
	parallel.Rows(pitch/8, func(lo, hi int) {
		var rows [binaryMaxFeatures]uint64 // 64 rows of at most 64 words
		for w := lo * 8; w < min(hi*8, words); w++ {
			batch := x[w*64 : min((w+1)*64, len(x))]
			for i, r := range batch {
				if !packBinary(rows[i*width:][:width], r) {
					invalid.Store(true)
					return
				}
			}
			for f := 0; f < d; f += 64 {
				var tile [64]uint64
				for i := range batch {
					tile[i] = rows[i*width+f/64]
				}
				transposeOLS(&tile)
				for i, v := range tile[:min(64, d-f)] {
					columns[(f+i)*pitch+w] = v
				}
			}
		}
	})
	if invalid.Load() {
		return nil
	}
	return columns
}

// Binary inner products count common set bits exactly. Walk set bits
// in sample order for the floating-point right hand side.
func binaryOLS(columns []uint64, y []float64, d, stride int, data []float64) {
	words := len(columns) / d
	intercept, rhs := data[d*stride:], data[(d+1)*stride:]
	band := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			col := columns[i*words:][:words]
			dst := data[i*stride:][:i+1]
			for j := range dst {
				other := columns[j*words:][:words]
				dst[j] = float64(olsIntersection(col, other))
			}
			intercept[i] = dst[i]
			var sum float64
			for k, v := range col {
				for ; v != 0; v &= v - 1 {
					sum += y[k*64+bits.TrailingZeros64(v)]
				}
			}
			rhs[i] = sum
		}
	}
	workers := min(d, parallel.Workers(), runtime.GOMAXPROCS(0))
	if workers == 1 {
		band(0, d)
	} else {
		cuts := triangularBands(d, workers)
		parallel.Rows(len(cuts)-1, func(lo, hi int) { band(d-cuts[hi], d-cuts[lo]) })
	}
	intercept[d] = float64(len(y))
	for _, v := range y {
		rhs[d] += v
	}
}
