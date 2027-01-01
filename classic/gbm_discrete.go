package classic

import "math"

// For byte-valued features the cumulative counts give exactly the same
// order statistics as sorting. Negative zero goes through the original
// sort to preserve the bit pattern of the selected threshold.
func (b *histBuilder) binByteColumn(x [][]float64, f int) bool {
	var counts [256]int
	highest := 0
	for _, row := range x {
		v := row[f]
		if math.Signbit(v) || v > 255 || float64(uint8(v)) != v {
			return false
		}
		value := int(uint8(v))
		counts[value]++
		highest = max(highest, value)
	}
	// Advance to each requested rank, omitting duplicate thresholds and
	// the maximum, which always leaves the right child empty.
	edges := make([]float64, 0, min(highest, b.nbins-1))
	value, end := 0, counts[0]
	for q := 1; q < b.nbins; q++ {
		rank := q * b.n / b.nbins
		for end <= rank {
			value++
			end += counts[value]
		}
		if end == b.n {
			break
		}
		if len(edges) == 0 || int(edges[len(edges)-1]) != value {
			edges = append(edges, float64(value))
		}
	}
	b.edges[f] = edges
	var codes [256]uint16
	bin := 0
	for v := range highest + 1 {
		if bin < len(edges) && v > int(edges[bin]) {
			bin++
		}
		codes[v] = uint16(bin)
	}
	for i, row := range x {
		b.binned[i*b.d+f] = codes[uint8(row[f])]
	}
	return true
}
