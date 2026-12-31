package classic

import (
	"math"
	"math/bits"
	"runtime"
	"slices"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

const knnTile = 16
const knnBins = 1024

// 1024 unsigned byte coordinates keep norms, doubled dot products and
// expanded distance thresholds well within signed 32-bit arithmetic.
const knnMaxFeatures = 1024

type packedKNN struct {
	regions            []knnRegion
	points             [][]float64
	order              []int
	start              [knnBins + 1]int
	codes              []knnWord
	norms              []int32
	scale, maxError    float64
	groups, k          int
	center, direction  []float64
	projMin, projScale float64
	fallback           func() *ballTree
}

func newPackedKNNSearch(x [][]float64, cfg knnConfig) *packedKNN {
	if cfg.metric != KNNEuclidean || cfg.k > knnTile {
		return nil
	}
	p := buildSearchIndex(x, knnMinPackedFeatures(len(x)), cfg.k)
	if p == nil {
		return nil
	}
	p.fallback = sync.OnceValue(func() *ballTree { return newBallTree(x, ballL2, true) })
	return p
}

// Full scans become more expensive relative to tree pruning as n grows.
// Native byte dot products cross over earlier than portable word scoring.
func knnMinPackedFeatures(n int) int {
	switch {
	case n <= 4096:
		if knnLaneBits == 8 {
			return 6
		}
		return 8
	case n <= 65536:
		if knnLaneBits == 8 {
			return 10
		}
		return 12
	default:
		return 16
	}
}

// Radius queries in DBSCAN use a separate fixed-size query buffer.
func newPackedIndex(x [][]float64) *packedKNN {
	if len(x) == 0 || len(x[0]) > 128 {
		return nil
	}
	// For larger data sets, a narrow tree query can skip more
	// work than even a projected scan of low-dimensional tiles.
	minFeatures := 4
	if len(x) > 8192 {
		minFeatures = knnMinPackedFeatures(len(x))
	}
	return buildPackedIndex(x, minFeatures)
}

func buildPackedIndex(x [][]float64, minFeatures int) *packedKNN {
	return buildSearchIndex(x, minFeatures, 0)
}

func buildSearchIndex(x [][]float64, minFeatures, k int) *packedKNN {
	if len(x) < 256 || !knnPackedAvailable {
		return nil
	}
	d := len(x[0])
	if d < minFeatures || d > knnMaxFeatures {
		return nil
	}
	samples := 256
	if d >= 64 {
		samples = 128
	}
	stride := (len(x) + samples - 1) / samples
	axis, center, scale, ok := knnEncodingRange(x, stride)
	if !ok {
		return nil
	}
	p := &packedKNN{points: x, groups: (d + 3) / 4, k: k}
	if k > 0 && p.splitRegions(axis, stride, center[axis], scale) {
		return p
	}
	if !knnVariesWithinBins(x, axis, center[axis], scale, stride) {
		return nil
	}
	if p.tryCommonIndex(axis, center, scale) {
		return p
	}
	if stride > 1 {
		axis, center, scale, ok = knnEncodingRange(x, 1)
		if !ok {
			return nil
		}
	}
	p.scale, p.center = scale, center
	p.allocate()
	p.pack(axis)
	return p
}

// Center each feature and use the widest feature to set one shared scale.
func knnEncodingRange(x [][]float64, stride int) (axis int, center []float64, scale float64, ok bool) {
	lo := append([]float64(nil), x[0]...)
	hi := append([]float64(nil), x[0]...)
	for i := stride; i < len(x); i += stride {
		row := x[i]
		for j := knnRangePrefix(lo, hi, row); j < len(row); j++ {
			v := row[j]
			lo[j], hi[j] = min(lo[j], v), max(hi[j], v)
		}
	}
	var largest float64
	axis = 0
	for j := range lo {
		largest = max(largest, math.Abs(lo[j]), math.Abs(hi[j]))
		if hi[j]-lo[j] > hi[axis]-lo[axis] {
			axis = j
		}
	}
	span := hi[axis] - lo[axis]
	// Keep norms and scaled differences in the normal float64 range. NaN
	// propagates through the extrema. A narrow spread relative to a large
	// common offset is better handled by direct differences in the tree.
	if !(largest >= 0x1p-480 && largest <= 0x1p480 && span >= largest/16) {
		return 0, nil, 0, false
	}
	for j := range lo {
		lo[j] = (lo[j] + hi[j]) * 0.5
	}
	return axis, lo, 2 * (knnZero - 1) / span, true
}

// A ball tree prunes effectively when one coordinate locates a point on
// a curve. Check whether rows in the same coordinate bin also stay close
// in the other dimensions. Sampling bounds the extra work during Fit.
func knnVariesWithinBins(x [][]float64, axis int, center, scale float64, stride int) bool {
	var first [256][]float64
	limit := 4 * float64(len(x[0])) / (scale * scale)
	near, far := 0, 0
	for i := 0; i < len(x); i += stride {
		row := x[i]
		bin, _ := knnByte((row[axis] - center) * scale)
		switch {
		case first[bin] == nil:
			first[bin] = row
		case knnClose(row, first[bin], limit):
			near++
		default:
			far++
		}
	}
	return far > near
}

// Only the comparison is needed here. Distant rows often exceed the
// threshold within the first few coordinates of a wide sample.
func knnClose(a, b []float64, limit float64) bool {
	var sum float64
	for j, v := range a {
		d := v - b[j]
		sum += d * d
		if sum > limit {
			return false
		}
	}
	return true
}

func knnByte(x float64) (byte, float64) {
	v := max(-knnZero, min(knnZero-1, math.RoundToEven(x)))
	return byte(int(v) + knnZero), x - v
}

// A failed common-range attempt leaves allocated buffers that the full
// packer overwrites, including partially written feature words.
func (p *packedKNN) allocate() {
	if p.codes != nil {
		return
	}
	p.order = make([]int, len(p.points))
	size := (len(p.points) + knnTile - 1) / knnTile * knnTile
	p.codes = make([]knnWord, size*p.groups)
	p.norms = make([]int32, size)
}

func (p *packedKNN) singleBin() {
	clear(p.direction)
	p.projScale = 0
	for i := 1; i < len(p.start); i++ {
		p.start[i] = len(p.order)
	}
	for i := range p.order {
		p.order[i] = i
	}
}

// Order the rows by their projection on a unit vector between two separated
// training points. A query radius also bounds displacement on this line.
func (p *packedKNN) pack(axis int) {
	low, high := p.points[0], p.points[0]
	for _, row := range p.points[1:] {
		if row[axis] < low[axis] {
			low = row
		}
		if row[axis] > high[axis] {
			high = row
		}
	}
	p.direction = make([]float64, len(low))
	var lengthSq float64
	for j := range low {
		v := (high[j] - low[j]) * p.scale
		p.direction[j] = v
		lengthSq += v * v
	}
	length := math.Sqrt(lengthSq)
	for j := range p.direction {
		p.direction[j] /= length
	}

	// The scaled coordinates occupy a cube of half-width knnZero. The
	// projection on a unit direction fits in a range of this width.
	p.projMin = -knnZero * math.Sqrt(float64(len(low)))
	p.projScale = (knnBins - 1) / (-2 * p.projMin)
	parts := min(runtime.GOMAXPROCS(0), (len(p.order)+511)/512)
	// If sampled projections are tightly grouped, sorting costs a full
	// pass and rarely excludes a tile. A single bin is exact because
	// every row participates in the packed scan, in input order.
	if len(low) >= 64 && p.narrowProjection() {
		p.singleBin()
	} else {
		bins := make([]uint16, len(p.points))
		p.fitBands(parts, func(_ int, lo, hi int) {
			for i := lo; i < hi; i++ {
				pos := knnProjectRow(p.points[i], p.center, p.direction)
				bins[i] = uint16(p.bin(pos * p.scale))
			}
		})
		for _, bin := range bins {
			p.start[int(bin)+1]++
		}
		for i := range knnBins {
			p.start[i+1] += p.start[i]
		}
		next := p.start
		for id, bin := range bins {
			p.order[next[bin]] = id
			next[bin]++
		}
	}
	errors := make([]float64, parts)
	p.fitBands(parts, func(part, lo, hi int) { errors[part] = p.packRows(lo, hi) })
	p.maxError = math.Sqrt(slices.Max(errors))
}

func (p *packedKNN) fitBands(parts int, work func(part, lo, hi int)) {
	if parts == 1 {
		work(0, 0, len(p.order))
		return
	}
	width := (len(p.order) + parts - 1) / parts
	parallel.Rows(parts, func(lo, hi int) {
		for part := lo; part < hi; part++ {
			from := part * width
			work(part, from, min(from+width, len(p.order)))
		}
	})
}

// Training rows lie within the fitted range, so their scaled coordinates
// round to [-knnZero+1,knnZero-1]. The exponent of bias gives a spacing
// of one. Adding it rounds to even and leaves the unsigned code in the
// low byte. Force rounding of the product before the addition.
func packedCoordinate(v, center, scale float64) (knnWord, float64) {
	const bias = 0x1.8p52 + knnZero
	x := float64((v - center) * scale)
	encoded := x + bias
	return knnWord(math.Float64bits(encoded) & 255), x - (encoded - bias)
}

// packRows writes disjoint rows of the scoring tiles and returns the
// largest squared encoding residual among those rows.
func (p *packedKNN) packRows(lo, hi int) float64 {
	var maxErrorSq float64
	for i := lo; i < hi; i++ {
		row := p.points[p.order[i]]
		tile := p.codes[i/knnTile*p.groups*knnTile:]
		j, norm, errSq := packKNNPrefix(tile[i%knnTile:], row, p.center, p.scale)
		for ; j+4 <= len(row); j += 4 {
			v := (*[4]float64)(row[j:])
			c := (*[4]float64)(p.center[j:])
			b0, r0 := packedCoordinate(v[0], c[0], p.scale)
			b1, r1 := packedCoordinate(v[1], c[1], p.scale)
			b2, r2 := packedCoordinate(v[2], c[2], p.scale)
			b3, r3 := packedCoordinate(v[3], c[3], p.scale)
			tile[j/4*knnTile+i%knnTile] = b0 | b1<<knnLaneBits | b2<<(2*knnLaneBits) | b3<<(3*knnLaneBits)
			norm += int32(b0*b0 + b1*b1 + b2*b2 + b3*b3)
			errSq += r0 * r0
			errSq += r1 * r1
			errSq += r2 * r2
			errSq += r3 * r3
		}
		if j < len(row) {
			tile[j/4*knnTile+i%knnTile] = 0
		}
		for ; j < len(row); j++ {
			b, e := packedCoordinate(row[j], p.center[j], p.scale)
			norm += int32(b * b)
			errSq += e * e
			tile[j/4*knnTile+i%knnTile] |= b << uint(j%4*knnLaneBits)
		}
		p.norms[i] = norm
		maxErrorSq = max(maxErrorSq, errSq)
	}
	return maxErrorSq
}

func (p *packedKNN) bin(pos float64) int {
	return int(max(0., min(knnBins-1, (pos-p.projMin)*p.projScale)))
}

func (p *packedKNN) nearest(q []float64, scratch *knnScratch) []neighbour {
	if p.regions != nil {
		return p.regionNeighbors(q, scratch)
	}
	if len(scratch.queryCodes) != p.groups {
		scratch.queryCodes = make([]knnWord, p.groups)
	}
	codes := scratch.queryCodes
	qNorm, pos, margin, ok := p.encodeQuery(q, codes)
	if !ok {
		return p.fallback().kNNInto(q, p.k, &scratch.h)
	}
	h := &scratch.h
	h.reset(p.k)
	bin := p.bin(pos)
	center := (p.start[bin] + p.start[bin+1]) / 2
	var seed, end int
	if len(p.order) >= 512 && p.groups >= 4 && margin <= 64 {
		seed, end = p.seedBlock(q, scratch, qNorm, bin, center, margin)
		if seed == 0 && end == len(p.order) {
			return h.ranked()
		}
	} else {
		seed = min(center, len(p.order)-knnTile) / knnTile * knnTile
		end = seed + knnTile
		for _, id := range p.order[seed:end] {
			h.considerSquared(squaredEuclidean(q, p.points[id]), id)
		}
	}
	// The relative and absolute slack cover roundoff in the radius, unit
	// direction and bounded scaled projections. All bin endpoints are inclusive.
	// Allow the absolute error budget to grow with the number of terms.
	radius := h.worst()*p.scale*(1+pruneSlack) + max(pruneSlack, float64(len(q))*1e-11)
	loBin, hiBin := p.bin(pos-radius), p.bin(pos+radius)
	lo := p.start[loBin] / knnTile * knnTile
	hi := min(len(p.order), (p.start[hiBin+1]+knnTile-1)/knnTile*knnTile)
	p.scan(q, codes, qNorm, margin, max(lo, end), hi, h)
	p.scan(q, codes, qNorm, margin, lo, min(seed, hi), h)
	return h.ranked()
}

// Triangle inequality gives ||code(q)-code(x)|| <= scale*||q-x|| plus
// the two encoding residual norms. The kernel computes integer scores
// using the dot product and stored norms. Only points outside the expanded
// radius can be discarded. The heap receives the original float64 distances.
func (p *packedKNN) scan(q []float64, codes []knnWord, qNorm int32, margin float64, lo, hi int, h *knnHeap) {
	var masks [4]uint64
	const step = 4 * knnTile
	for ; lo < hi; lo += step {
		bound := h.worst()*p.scale*(1+pruneSlack) + margin
		limit := int32(min(bound*bound, float64(math.MaxInt32))) - qNorm
		tiles := (min(step, hi-lo) + knnTile - 1) / knnTile
		knnScoreMasks(masks[:tiles], p.codes[lo*p.groups:], codes, p.norms[lo:], limit)
		var ids [4]int
		count := 0
		for t, m := range masks[:tiles] {
			for mask := m & 0x1111111111111111; mask != 0; mask &= mask - 1 {
				i := lo + t*knnTile + bits.TrailingZeros64(mask)/4
				if i >= len(p.order) {
					continue
				}
				ids[count] = p.order[i]
				count++
				if count == len(ids) {
					p.verifyFour(q, h, ids)
					count = 0
				}
			}
		}
		for _, id := range ids[:count] {
			if sq := squaredEuclidean(q, p.points[id]); sq <= h.squaredLimit {
				h.considerSquared(sq, id)
			}
		}
	}
}

func (p *packedKNN) encodeQuery(q []float64, codes []knnWord) (qNorm int32, pos, margin float64, ok bool) {
	start, qNorm, errSq := packQueryPrefix(codes, q, p.center, p.scale)
	if !(errSq <= 64*64) {
		// Recheck exceptional values with the scalar range guard.
		start, qNorm, errSq = 0, 0, 0
	}
	clear(codes[start/4:])
	if start != 0 && p.projScale != 0 {
		pos = knnProjectRow(q[:start], p.center, p.direction)
	}
	for j := start; j < len(q); j++ {
		v := q[j]
		delta := v - p.center[j]
		scaled := delta * p.scale
		if !(scaled >= -0x1p20 && scaled <= 0x1p20) {
			return 0, 0, 0, false
		}
		b, e := knnByte(scaled)
		lane := j % 4
		if knnReverseQuery {
			lane = 3 - lane
		}
		codes[j/4] |= knnWord(b) << uint(lane*knnLaneBits)
		pos += delta * p.direction[j]
		qNorm += int32(b) * int32(b)
		errSq += e * e
	}

	return qNorm, pos * p.scale, math.Sqrt(errSq) + p.maxError + pruneSlack, true
}

// seedBlock fills the exact heap using an interval of complete tiles.
// The returned half-open range is excluded from subsequent scans.
func (p *packedKNN) seedBlock(q []float64, s *knnScratch, norm int32, bin, center int, margin float64) (int, int) {
	n := len(p.order) / knnTile * knnTile
	// A wide projection can distinguish well separated populations.
	// In that case establish a local bound before scanning other bins.
	// Portable scoring also favors a smaller block.
	size := min(n, knnScoreBlock)
	if knnLaneBits != 8 || !p.broadScan(bin, n) {
		size = 512
	}
	// Use complete tiles so every lane is a real training row.
	lo := min(n-size, max(0, center-size/2)) / knnTile * knnTile
	p.scoreBlock(q, s, norm, margin, lo, size)
	return lo, lo + size
}

func (p *packedKNN) scoreBlock(q []float64, s *knnScratch, norm int32, margin float64, lo, size int) {
	if cap(s.packedScores) < size {
		s.packedScores = make([]int32, size)
	}
	scores := s.packedScores[:size]
	var mins [knnTile]int32
	knnBlockScores(scores, p.codes[lo*p.groups:], s.queryCodes, p.norms[lo:], &mins)
	p.verifyScores(q, &s.h, norm, margin, lo, scores, &mins)
}

// Return true if a quarter of the projection range around the query
// already contains at least three quarters of the training rows.
func (p *packedKNN) broadScan(bin, n int) bool {
	span := p.start[min(knnBins, bin+knnBins/8+1)] - p.start[max(0, bin-knnBins/8)]
	return span >= n-n/4
}

const knnScoreBlock = 4096

func (p *packedKNN) verifyScores(q []float64, h *knnHeap, norm int32, margin float64, lo int, scores []int32, mins *[knnTile]int32) {
	// Each lane represents a disjoint set of points. The kth smallest
	// lane minimum witnesses at least k distinct candidates. Expand for
	// quantization errors of both witnesses and possible replacements.
	var kth int32
	switch p.k {
	case 1:
		kth = slices.Min(mins[:])
	case knnTile:
		kth = slices.Max(mins[:])
	default:
		slices.Sort(mins[:])
		kth = mins[p.k-1]
	}
	// At most 1024 byte coordinates and margin <= 64 keep the
	// expanded squared bound comfortably within int32.
	radius := math.Sqrt(float64(kth+norm)) + margin
	if h.full() {
		radius = min(radius, h.worst()*p.scale)
	}
	bound := radius*(1+pruneSlack) + margin + pruneSlack
	limit := int32(bound*bound) - norm
	// Verify the closest encoded rows first. The kth lane minimum
	// guarantees at least k real candidates, even with repeated scores.
	first := int32(math.MinInt32)
	if len(q) >= 128 && !h.full() {
		p.verifyMask(q, h, norm, margin, lo, scores, first, kth)
		bound = h.worst()*p.scale*(1+pruneSlack) + margin
		limit = min(limit, int32(min(bound*bound, float64(math.MaxInt32)))-norm)
		if limit <= kth {
			return
		}
		first = kth + 1
	}
	p.verifyMask(q, h, norm, margin, lo, scores, first, limit)
}

func (p *packedKNN) verifyMask(q []float64, h *knnHeap, norm int32, margin float64, lo int, scores []int32, first, limit int32) {
	var scratch [knnScoreBlock / knnTile]uint64
	masks := scratch[:len(scores)/knnTile]
	knnBlockMasks(masks, scores, limit)
	var ids [4]int
	count := 0
	for t, m := range masks {
		for mask := m & 0x1111111111111111; mask != 0; mask &= mask - 1 {
			index := t*knnTile + bits.TrailingZeros64(mask)/4
			if scores[index] < first || scores[index] > limit {
				continue
			}
			ids[count] = p.order[lo+index]
			count++
			if count == len(ids) {
				p.verifyFour(q, h, ids)
				count = 0
				// Rescaled exterior queries pass zero margin because their
				// adjusted scores have a different constant offset.
				if margin != 0 && h.full() {
					bound := h.worst()*p.scale*(1+pruneSlack) + margin
					limit = min(limit, int32(min(bound*bound, float64(math.MaxInt32)))-norm)
				}
			}
		}
	}
	p.verifyTail(q, h, ids[:count])
}

// Keep independent sums in flight even when the last group is short.
func (p *packedKNN) verifyTail(q []float64, h *knnHeap, ids []int) {
	switch len(ids) {
	case 1:
		h.considerSquared(squaredEuclidean(q, p.points[ids[0]]), ids[0])
	case 2:
		a, b := p.points[ids[0]], p.points[ids[1]]
		var sa, sb float64
		for j, v := range q {
			da, db := v-a[j], v-b[j]
			sa += da * da
			sb += db * db
		}
		h.considerSquared(sa, ids[0])
		h.considerSquared(sb, ids[1])
	case 3:
		a, b, c := p.points[ids[0]], p.points[ids[1]], p.points[ids[2]]
		sa, sb, sc, _ := squaredDistances4(q, a, b, c, c)
		h.considerSquared(sa, ids[0])
		h.considerSquared(sb, ids[1])
		h.considerSquared(sc, ids[2])
	}
}

// Interleave four independent exact sums in feature order. Delaying a
// radius update can admit extra candidates but cannot discard a neighbor.
func (p *packedKNN) verifyFour(q []float64, h *knnHeap, ids [4]int) {
	a, b, c, d := ids[0], ids[1], ids[2], ids[3]
	da, db, dc, dd := squaredDistances4(q, p.points[a], p.points[b], p.points[c], p.points[d])
	if da <= h.squaredLimit {
		h.considerSquared(da, a)
	}
	if db <= h.squaredLimit {
		h.considerSquared(db, b)
	}
	if dc <= h.squaredLimit {
		h.considerSquared(dc, c)
	}
	if dd <= h.squaredLimit {
		h.considerSquared(dd, d)
	}
}

// Independent partial sums keep long projections off a single dependency
// chain. These positions only determine bins. The absolute pruning slack
// covers the change of order for the bounded scaled terms.
func knnProjectRow(row, center, direction []float64) float64 {
	var b, c, d float64
	j, a := knnProjectionPrefix(row, center, direction)
	for ; j+4 <= len(row); j += 4 {
		x := (*[4]float64)(row[j:])
		m := (*[4]float64)(center[j:])
		v := (*[4]float64)(direction[j:])
		a += (x[0] - m[0]) * v[0]
		b += (x[1] - m[1]) * v[1]
		c += (x[2] - m[2]) * v[2]
		d += (x[3] - m[3]) * v[3]
	}
	for ; j < len(row); j++ {
		a += (row[j] - center[j]) * direction[j]
	}
	return (a + b) + (c + d)
}

func (p *packedKNN) narrowProjection() bool {
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := range 32 {
		pos := knnProjectRow(p.points[i*len(p.points)/32], p.center, p.direction) * p.scale
		lo, hi = min(lo, pos), max(hi, pos)
	}
	if (hi-lo)*p.projScale >= knnBins/4 {
		return false
	}
	// Even a small fraction of the full range can separate clusters.
	// Keep projection pruning if the observed spread spans typical
	// distances between nearby rows.
	spread := (hi - lo) / p.scale
	return !knnCloseSample(p.points, spread*spread)
}

func knnCloseSample(x [][]float64, limit float64) bool {
	for i := range 8 {
		j := i * len(x) / 8
		if knnClose(x[j], x[j+i+1], limit) {
			return true
		}
	}
	return false
}
