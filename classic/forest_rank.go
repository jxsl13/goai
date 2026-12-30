package classic

import (
	"math"
	"math/bits"

	"github.com/jxsl13/goai/internal/parallel"
)

// Reuse the feature ordering across bootstrap draws. Ranks encode the
// exact float bit order used by radixByFeature, including signed zeros.
// The actual values are still used in the threshold and impurity tests.
type forestRanks struct {
	columns [][]uint16
	shift   uint
}

func makeForestRanks(x [][]float64, trees, features int) *forestRanks {
	n, d := len(x), len(x[0])
	// Amortize the presort over repeated draws. Keep shared scratch under
	// 32 MiB, and use the original float radix for larger rank domains.
	if n < treeRadixCutoff || n > 1<<16 || d > (16<<20)/n || trees*features < 2*d {
		return nil
	}
	table := &forestRanks{columns: make([][]uint16, d), shift: uint((bits.Len(uint(n-1)) + 1) / 2)}
	data := make([]uint16, n*d)
	parts := min(d, max(1, n*d/8192))
	parallel.Rows(parts, func(lo, hi int) {
		order := make([]int, n)
		b := cartBuilder{x: x, radixKeys: make([]uint64, n), radixTmpK: make([]uint64, n), radixTmpI: make([]int, n)}
		for f := lo * d / parts; f < hi*d/parts; f++ {
			for i := range order {
				order[i] = i
			}
			b.radixByFeature(order, f)
			ranks := data[f*n : (f+1)*n : (f+1)*n]
			rank := uint16(0)
			prev := math.Float64bits(x[order[0]][f])
			for _, id := range order {
				key := math.Float64bits(x[id][f])
				if key != prev {
					rank++
					prev = key
				}
				ranks[id] = rank
			}
			table.columns[f] = ranks
		}
	})
	return table
}

// Two stable counting passes preserve the input order for equal keys.
// Bootstrap positions stay distinct even when they name the same row.
func (b *cartBuilder) sortRanks(order []int, f int) {
	ranks := b.ranks.columns[f]
	shift := b.ranks.shift
	mask := uint16(1<<shift - 1)
	var low, high [256]uint32
	keys := b.radixKeys[:len(order)]
	for i, id := range order {
		v := ranks[b.sample[id]]
		keys[i] = uint64(v)
		low[v&mask]++
		high[v>>shift]++
	}
	var l, h uint32
	for i := 0; i <= int(mask); i++ {
		low[i], l = l, l+low[i]
		high[i], h = h, h+high[i]
	}
	tmp := b.radixTmpI[:len(order)]
	for i, id := range order {
		bucket := uint16(keys[i]) & mask
		// At most 16 bits for the bootstrap ID and eight for the
		// high digit. Carry both through the first pass to avoid a
		// second indirect gather through the bootstrap sample.
		tmp[low[bucket]] = id<<shift | int(keys[i]>>shift)
		low[bucket]++
	}
	for _, packed := range tmp {
		bucket := uint16(packed) & mask
		order[high[bucket]] = packed >> shift
		high[bucket]++
	}
}
