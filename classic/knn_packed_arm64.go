//go:build darwin && arm64 && goexperiment.simd

package classic

import (
	"math"
	"math/bits"
	"sync"
	"syscall"
)

var knnHasDotProduct = func() bool {
	flag, err := syscall.SysctlUint32("hw.optional.arm.FEAT_DotProd")
	return err == nil && flag != 0
}()

// Each tile holds 16 training points. A group holds four consecutive
// features of each point, in the order consumed by an ARM UDOT instruction.
const knnTile = 16

//go:noescape
func knnDotMasks(dst *uint64, codes *byte, q *uint32, norms *int32, groups, tiles int, limit int32)

type packedKNN struct {
	points          [][]float64
	order           []int
	start           [257]int
	codes           []byte
	norms           []int32
	scale, maxError float64
	axis, groups, k int
	fallback        func() *ballTree
}

func newPackedKNNSearch(x [][]float64, cfg knnConfig) knnSearch {
	d := len(x[0])
	if !knnHasDotProduct || cfg.metric != KNNEuclidean || len(x) < 256 || d < 16 || d > 128 || cfg.k > knnTile {
		return nil
	}
	stride := (len(x) + 255) / 256
	axis, scale, ok := knnEncodingRange(x, stride)
	if !ok || !knnVariesWithinBins(x, axis, scale, stride) {
		return nil
	}
	if stride > 1 {
		axis, scale, ok = knnEncodingRange(x, 1)
		if !ok {
			return nil
		}
	}
	p := &packedKNN{points: x, order: make([]int, len(x)), scale: scale, axis: axis, groups: (d + 3) / 4, k: cfg.k}
	p.pack()
	p.fallback = sync.OnceValue(func() *ballTree { return newBallTree(x, ballL2, true) })
	return p.nearest
}

// Choose a power-of-two scale and the coordinate with the widest spread.
func knnEncodingRange(x [][]float64, stride int) (axis int, scale float64, ok bool) {
	lo := append([]float64(nil), x[0]...)
	hi := append([]float64(nil), x[0]...)
	for i := stride; i < len(x); i += stride {
		row := x[i]
		for j, v := range row {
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
	// Keep squared distances and the power-of-two scale well within the
	// normal float64 range. NaN propagates through the extrema above.
	if !(largest >= 0x1p-480 && largest <= 0x1p480) {
		return 0, 0, false
	}
	scale = math.Ldexp(1, 6-math.Ilogb(largest))
	if (hi[axis]-lo[axis])*scale < 16 {
		return 0, 0, false // too few distinct coordinate bins to screen effectively
	}
	return axis, scale, true
}

// A ball tree prunes effectively when one coordinate locates a point on
// a curve. Check whether rows in the same coordinate bin also stay close
// in the other dimensions. Sampling bounds the extra work during Fit.
func knnVariesWithinBins(x [][]float64, axis int, scale float64, stride int) bool {
	var first [256][]float64
	limit := 4 * float64(len(x[0])) / (scale * scale)
	near, far := 0, 0
	for i := 0; i < len(x); i += stride {
		row := x[i]
		bin, _ := knnByte(row[axis] * scale)
		switch {
		case first[bin] == nil:
			first[bin] = row
		case squaredEuclidean(row, first[bin]) <= limit:
			near++
		default:
			far++
		}
	}
	return far > near
}

func knnByte(x float64) (byte, float64) {
	v := max(-128., min(127., math.RoundToEven(x)))
	return byte(int(v) + 128), x - v
}

func (p *packedKNN) pack() {
	for _, row := range p.points {
		c, _ := knnByte(row[p.axis] * p.scale)
		p.start[int(c)+1]++
	}
	for i := range 256 {
		p.start[i+1] += p.start[i]
	}
	next := p.start
	size := (len(p.points) + knnTile - 1) / knnTile * knnTile
	p.codes = make([]byte, size*p.groups*4)
	p.norms = make([]int32, size)
	for id, row := range p.points {
		c, _ := knnByte(row[p.axis] * p.scale)
		i := next[c]
		next[c]++
		p.order[i] = id
		tile := p.codes[i/knnTile*p.groups*knnTile*4:]
		var norm int32
		var errSq float64
		for j, v := range row {
			b, e := knnByte(v * p.scale)
			norm += int32(b) * int32(b)
			errSq += e * e
			tile[(j/4*knnTile+i%knnTile)*4+j%4] = b
		}
		p.norms[i] = norm
		p.maxError = max(p.maxError, errSq)
	}
	p.maxError = math.Sqrt(p.maxError)
}

func (p *packedKNN) nearest(q []float64, scratch *knnScratch) []neighbour {
	if len(scratch.queryCodes) != p.groups {
		scratch.queryCodes = make([]uint32, p.groups)
	}
	codes := scratch.queryCodes
	clear(codes)
	var qNorm int32
	var errSq float64
	for j, v := range q {
		scaled := v * p.scale
		if !(scaled >= -128 && scaled <= 128) {
			return p.fallback().kNNInto(q, p.k, &scratch.h)
		}
		b, e := knnByte(scaled)
		codes[j/4] |= uint32(b) << uint(j%4*8)
		qNorm += int32(b) * int32(b)
		errSq += e * e
	}
	h := &scratch.h
	h.reset(p.k)
	axis := q[p.axis] * p.scale
	bin, _ := knnByte(axis)
	seed := min((p.start[bin]+p.start[int(bin)+1])/2, len(p.order)-knnTile) / knnTile * knnTile
	for _, id := range p.order[seed : seed+knnTile] {
		h.considerSquared(squaredEuclidean(q, p.points[id]), id)
	}
	// A point within the current radius must also be within that radius on
	// the widest coordinate. Allow one code unit for rounding and clipping.
	radius := h.worst()*p.scale*(1+pruneSlack) + pruneSlack
	loBin := int(max(0., min(255., math.Floor(axis-radius+127))))
	hiBin := int(max(0., min(255., math.Ceil(axis+radius+129))))
	lo := p.start[loBin] / knnTile * knnTile
	hi := min(len(p.order), (p.start[hiBin+1]+knnTile-1)/knnTile*knnTile)
	margin := math.Sqrt(errSq) + p.maxError + pruneSlack
	p.scan(q, codes, qNorm, margin, max(lo, seed+knnTile), hi, h)
	p.scan(q, codes, qNorm, margin, lo, min(seed, hi), h)
	return h.ranked()
}

// Triangle inequality gives ||code(q)-code(x)|| <= scale*||q-x|| plus
// the two encoding residual norms. UDOT computes integer squared distances
// using the dot product and stored norms. Only points outside the expanded
// radius can be discarded. The heap receives the original float64 distances.
func (p *packedKNN) scan(q []float64, codes []uint32, qNorm int32, margin float64, lo, hi int, h *knnHeap) {
	var masks [4]uint64
	const step = 4 * knnTile
	for ; lo < hi; lo += step {
		bound := h.worst()*p.scale*(1+pruneSlack) + margin
		limit := int32(min(bound*bound, float64(math.MaxInt32))) - qNorm
		tiles := (min(step, hi-lo) + knnTile - 1) / knnTile
		knnDotMasks(&masks[0], &p.codes[lo*p.groups*4], &codes[0], &p.norms[lo], p.groups, tiles, limit)
		for t, m := range masks[:tiles] {
			for mask := m & 0x1111111111111111; mask != 0; mask &= mask - 1 {
				i := lo + t*knnTile + bits.TrailingZeros64(mask)/4
				if i < len(p.order) {
					id := p.order[i]
					h.considerSquared(squaredEuclidean(q, p.points[id]), id)
				}
			}
		}
	}
}
