//go:build !purego && !race

package classic

import "github.com/jxsl13/goai/internal/parallel"

//go:noescape
func histPair16(sums *[32]float64, counts *[16]uint16, codes *uint16, y *float64, idx *int, n, d, start int)

// For two bins the low bit of each flat code selects the destination.
// Count right assignments in uint16 lanes and sum both bins independently
// in sample order. Bound the number of additions per call.
func (b *histBuilder) buildPairs(idx []int, buf int) bool {
	if !b.flat || b.nbins != 2 || b.d < 16 || len(idx) < 32 {
		return false
	}
	groups := b.d / 16
	if len(idx)*b.d >= histBuildParWork && groups > 1 {
		parallel.Rows(groups, func(lo, hi int) { b.buildPairBand(idx, buf, lo, hi) })
	} else {
		b.buildPairBand(idx, buf, 0, groups)
	}
	return true
}

func (b *histBuilder) buildPairBand(idx []int, buf, lo, hi int) {
	var sums [32]float64
	var counts [16]uint16
	h := b.hist[buf]
	for g := lo; g < hi; g++ {
		f := g * 16
		bins := h[2*f:][:32]
		// Restart the integer counts before a lane could overflow, but
		// resume each floating-point accumulator without regrouping terms.
		var right [16]int32
		for start := 0; start < len(idx); start += 65535 {
			n := min(len(idx)-start, 65535)
			histPair16(&sums, &counts, &b.binned[f], &b.y[0], &idx[start], n, b.d, start)
			for j, v := range counts {
				right[j] += int32(v)
			}
		}
		for j, n := range right {
			bins[2*j].cnt = int32(len(idx)) - n
			bins[2*j+1].cnt = n
			bins[2*j].sum = sums[j]
			bins[2*j+1].sum = sums[j+16]
		}
	}
	if hi == b.d/16 && b.d%16 != 0 {
		b.buildHistBand(idx, buf, hi*16, b.d)
	}
}
