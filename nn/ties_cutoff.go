package nn

import "math"

// Magnitudes have the same ordering as their unsigned IEEE bits.
// Count the exponent and two mantissa bits first, then refine only
// the bucket containing the last retained entry.
func trimTIES(v []float64, keep int) {
	if keep >= len(v) {
		return
	}
	if keep <= 0 {
		clear(v)
		return
	}
	if len(v) < 2048 {
		trimIndexed(v, keep)
		return
	}
	const shift = 50
	var counts [8192]int
	for _, x := range v {
		if math.IsNaN(x) {
			trimIndexed(v, keep)
			return
		}
		counts[math.Float64bits(math.Abs(x))>>shift]++
	}
	bucket := len(counts) - 1
	for keep > counts[bucket] {
		keep -= counts[bucket]
		bucket--
	}
	prefix := uint64(bucket) << shift
	// Write candidates contiguously. One spare slot absorbs nonmatching
	// entries after the last candidate without a data-dependent branch.
	keys := make([]uint64, counts[bucket]+1)
	used := 0
	for _, x := range v {
		k := math.Float64bits(math.Abs(x))
		keys[used] = k
		if k>>shift == uint64(bucket) {
			used++
		}
	}
	keys = keys[:used]
	// Discard smaller and larger buckets after each ten-bit pass.
	// Keep is the remaining quota within the selected prefix.
	for bits := shift - 10; bits >= 0; bits -= 10 {
		if len(keys) == 1 {
			prefix = keys[0]
			break
		}
		var hist [1024]int
		for _, k := range keys {
			hist[(k>>bits)&1023]++
		}
		b := len(hist) - 1
		for keep > hist[b] {
			keep -= hist[b]
			b--
		}
		prefix |= uint64(b) << bits
		if bits == 0 {
			break
		}
		next := keys[:0]
		for _, k := range keys {
			if k>>bits == prefix>>bits {
				next = append(next, k)
			}
		}
		keys = next
	}
	// A forward pass gives earlier indices priority for a tied cutoff.
	threshold := math.Float64frombits(prefix)
	for i, x := range v {
		a := math.Abs(x)
		if a == threshold {
			keep--
			if keep >= 0 {
				continue
			}
		}
		if a <= threshold {
			x = 0
		}
		v[i] = x
	}
}
