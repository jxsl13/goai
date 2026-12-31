package classic

import (
	"math"
	"math/bits"
	"slices"
	"sync"
)

// A global byte scale can discard most of the resolution inside a
// compact population. Use sampled gaps to propose cuts, then check
// the actual extent of every group before using independent scales.
const maxKNNRegions = 8

type knnRegion struct {
	lo, hi []float64
	index  *packedKNN
	norms  func() []float64
}

func (p *packedKNN) splitRegions(axis, stride int, center, scale float64) bool {
	n := len(p.points)
	d := len(p.points[0])
	if n < 512 || d < 16 {
		return false
	}
	// Map the sampled range to 64 bins. A run of at least eight
	// empty bins suggests separate populations. Unsampled points
	// in the gaps still belong to exactly one side of each cut.
	// Also sample consecutive rows so a regular input order cannot
	// hide alternating groups from a stride that is a multiple of two.
	half := (knnZero - 1) / scale
	low, high := center-half, center+half
	for _, row := range p.points[:64] {
		low, high = min(low, row[axis]), max(high, row[axis])
	}
	if !(high > low && high-low <= 0x1p481) {
		return false
	}
	scale = 2 * (knnZero - 1) / (high - low)
	center = (low + high) * .5
	binScale := 32 * scale / (knnZero - 1)
	var occupied uint64
	mark := func(row []float64) {
		b := int((row[axis]-center)*binScale + 32)
		occupied |= 1 << uint(max(0, min(63, b)))
	}
	for _, row := range p.points[:64] {
		mark(row)
	}
	for i := 0; i < n; i += stride {
		mark(p.points[i])
	}
	// Cuts are at least nine bins apart, hence at most seven fit.
	var cuts [maxKNNRegions - 1]float64
	count, prev, first := 0, 0, 0
	for occupied != 0 {
		b := bits.TrailingZeros64(occupied)
		if b-prev > 8 {
			cuts[count] = center + (float64(b+prev+1)*.5-32)/binScale
			count++
			first = b
		}
		// Broad populations are already well resolved at the global scale.
		if b-first >= 24 {
			return false
		}
		prev = b
		occupied &= occupied - 1
	}
	if count == 0 {
		return false
	}
	count++
	var sizes [maxKNNRegions]int
	group := func(v float64) int {
		j := 0
		for j < count-1 && v >= cuts[j] {
			j++
		}
		return j
	}
	for _, row := range p.points {
		sizes[group(row[axis])]++
	}
	for _, size := range sizes[:count] {
		if size < knnTile {
			return false
		}
	}
	regions := make([]knnRegion, count)
	ids := make([]int, n)
	for j := range regions {
		size := sizes[j]
		regions[j].index = &packedKNN{points: p.points, groups: p.groups, k: p.k, order: ids[:0:size]}
		ids = ids[size:]
	}
	for id, row := range p.points {
		local := regions[group(row[axis])].index
		local.order = append(local.order, id)
	}
	for i := range regions {
		if !regions[i].bounds(scale) {
			return false
		}
	}
	parallelBands(len(regions), n*d/len(regions), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			regions[i].pack()
		}
	})
	p.regions = regions
	return true
}

func (r *knnRegion) bounds(globalScale float64) bool {
	p := r.index
	first := p.points[p.order[0]]
	r.lo, r.hi = slices.Clone(first), slices.Clone(first)
	for _, id := range p.order[1:] {
		row := p.points[id]
		for j := knnRangePrefix(r.lo, r.hi, row); j < len(row); j++ {
			r.lo[j], r.hi[j] = min(r.lo[j], row[j]), max(r.hi[j], row[j])
		}
	}
	var span, largest float64
	for j, v := range r.lo {
		span = max(span, r.hi[j]-v)
		largest = max(largest, math.Abs(v), math.Abs(r.hi[j]))
	}
	// Reject nonfinite or ill-scaled data, and require a substantial
	// resolution gain over the original index. Subtract the local
	// center before scaling to retain precision at nonzero offsets.
	if !(largest <= 0x1p480 && span >= max(0x1p-480, largest/65536) && span*globalScale < knnZero-1) {
		return false
	}
	p.scale = 2 * (knnZero - 1) / span
	return true
}

func (r *knnRegion) pack() {
	p := r.index
	p.center = make([]float64, len(r.lo))
	for i, v := range r.lo {
		p.center[i] = (v + r.hi[i]) * .5
	}
	p.direction = make([]float64, len(r.lo))
	size := (len(p.order) + knnTile - 1) / knnTile * knnTile
	p.codes = make([]knnWord, size*p.groups)
	p.norms = make([]int32, size)
	p.maxError = math.Sqrt(p.packRows(0, len(p.order)))
	// Only queries too far from the local center need a norm
	// correction. Share the immutable result across workers.
	r.norms = sync.OnceValue(func() []float64 {
		result := make([]float64, len(p.order))
		for j, id := range p.order {
			result[j] = squaredEuclidean(p.points[id], p.center) * p.scale * p.scale
		}
		return result
	})
}

// The distance to the nearest point of the box is a lower bound for
// all its rows. Sum in feature order and include the rounded tie radius.
func (r *knnRegion) lower(q []float64) float64 {
	var sq float64
	for j, v := range q {
		delta := max(r.lo[j]-v, v-r.hi[j], 0)
		sq += delta * delta
	}
	return sq
}

func (p *packedKNN) regionNeighbors(q []float64, s *knnScratch) []neighbour {
	if slices.ContainsFunc(q, math.IsNaN) {
		return p.fallback().kNNInto(q, p.k, &s.h)
	}
	var bounds [maxKNNRegions]float64
	best := 0
	for i := range p.regions {
		bounds[i] = p.regions[i].lower(q)
		if bounds[i] < bounds[best] {
			best = i
		}
	}
	s.h.reset(p.k)
	p.regions[best].searchRegion(q, s)
	for i := range p.regions {
		if i != best && bounds[i] <= s.h.squaredLimit {
			p.regions[i].searchRegion(q, s)
		}
	}
	return s.h.ranked()
}

func (r *knnRegion) searchRegion(q []float64, s *knnScratch) {
	p := r.index
	if len(s.queryCodes) != p.groups {
		s.queryCodes = make([]knnWord, p.groups)
	}
	norm, _, margin, ok := p.encodeQuery(q, s.queryCodes)
	if ok && margin > 64 {
		r.searchOutside(q, s)
		return
	}
	if !ok {
		for _, id := range p.order {
			s.h.considerSquared(squaredEuclidean(q, p.points[id]), id)
		}
		return
	}
	n := len(p.order) / knnTile * knnTile
	for lo := 0; lo < n; lo += knnScoreBlock {
		p.scoreBlock(q, s, norm, margin, lo, min(knnScoreBlock, n-lo))
	}
	p.scan(q, s.queryCodes, norm, margin, n, len(p.order), &s.h)
}

// For a query outside a region, shrink its centered coordinates by a
// common factor a to avoid saturating individual bytes. In scaled units,
// |X-aQ|² - (1-a)|X|² = a|X-Q|² - a(1-a)|Q|².
// The last term is constant across the region, so the adjusted scores
// can filter candidates before exact verification in the original metric.
func (r *knnRegion) searchOutside(q []float64, s *knnScratch) {
	p := r.index
	var peak float64
	for j, v := range q {
		peak = max(peak, math.Abs(v-p.center[j])*p.scale)
	}
	a := (knnZero - 1) / peak
	clear(s.queryCodes)
	var errSq float64
	for j, v := range q {
		code, e := knnByte((v - p.center[j]) * p.scale * a)
		errSq += e * e
		lane := j % 4
		if knnReverseQuery {
			lane = 3 - lane
		}
		s.queryCodes[j/4] |= knnWord(code) << uint(lane*knnLaneBits)
	}
	// Each encoded vector has norm at most knnZero*sqrt(d). Bound
	// squared-distance error with (2*distance + margin)*margin.
	// Include truncation of the correction and slack for float64 sums.
	margin := p.maxError + math.Sqrt(errSq) + pruneSlack
	d := float64(len(q))
	slack := (4*knnZero*math.Sqrt(d)+margin)*margin + 2 + pruneSlack*d*peak*peak
	norms := r.norms()
	n := len(p.order) / knnTile * knnTile
	size := min(n, knnScoreBlock)
	if cap(s.packedScores) < 2*size {
		s.packedScores = make([]int32, 2*size)
	}
	for lo := 0; lo < n; lo += size {
		count := min(size, n-lo)
		scores := s.packedScores[:count]
		var mins [knnTile]int32
		adjusted := s.packedScores[size : size+count]
		for j, v := range norms[lo : lo+count] {
			adjusted[j] = p.norms[lo+j] - int32((1-a)*v)
		}
		knnBlockScores(scores, p.codes[lo*p.groups:], s.queryCodes, adjusted, &mins)
		slices.Sort(mins[:])
		limit := min(float64(math.MaxInt32), float64(mins[p.k-1])+2*slack)
		p.verifyMask(q, &s.h, 0, 0, lo, scores, math.MinInt32, int32(limit))
	}
	for _, id := range p.order[n:] {
		s.h.considerSquared(squaredEuclidean(q, p.points[id]), id)
	}
}
