//go:build !(darwin && arm64 && !purego)

package classic

import "math/bits"

type knnWord = uint64

const knnPackedAvailable = bits.UintSize == 64
const knnZero = 64
const knnLaneBits = 16
const knnReverseQuery = true

// Four unsigned seven-bit coordinates occupy four base-65536 digits. The
// query stores its four digits in reverse order. Multiplication places the
// dot product in the top digit. No lower coefficient can carry into it
// because even four products sum to at most 4*127*127 < 65536.
type knnDots4 struct{ a, b, c, d uint32 }

func (s knnDots4) add(q uint64, w []uint64) knnDots4 {
	v := (*[4]uint64)(w)
	return knnDots4{
		a: s.a + uint32(q*v[0]>>48),
		b: s.b + uint32(q*v[1]>>48),
		c: s.c + uint32(q*v[2]>>48),
		d: s.d + uint32(q*v[3]>>48),
	}
}

func (s knnDots4) mask(norms []int32, limit int32) uint64 {
	n := (*[4]int32)(norms)
	var m uint64
	if n[0]-2*int32(s.a) <= limit {
		m |= 1
	}
	if n[1]-2*int32(s.b) <= limit {
		m |= 1 << 4
	}
	if n[2]-2*int32(s.c) <= limit {
		m |= 1 << 8
	}
	if n[3]-2*int32(s.d) <= limit {
		m |= 1 << 12
	}
	return m
}

func knnScoreMasks(dst []uint64, codes, q []knnWord, norms []int32, limit int32) {
	for tile := range dst {
		var a, b, c, d knnDots4
		for _, word := range q {
			v := codes[:knnTile]
			a = a.add(word, v[:4])
			b = b.add(word, v[4:8])
			c = c.add(word, v[8:12])
			d = d.add(word, v[12:16])
			codes = codes[knnTile:]
		}
		n := norms[:knnTile]
		dst[tile] = a.mask(n[:4], limit) | b.mask(n[4:8], limit)<<16 |
			c.mask(n[8:12], limit)<<32 | d.mask(n[12:16], limit)<<48
		norms = norms[knnTile:]
	}
}

func (s knnDots4) distances(dst, norms []int32, mins []int32) {
	scores := (*[4]int32)(dst)
	n := (*[4]int32)(norms)
	m := (*[4]int32)(mins)
	scores[0] = n[0] - 2*int32(s.a)
	scores[1] = n[1] - 2*int32(s.b)
	scores[2] = n[2] - 2*int32(s.c)
	scores[3] = n[3] - 2*int32(s.d)
	for j, v := range scores {
		m[j] = min(m[j], v)
	}
}

func knnBlockScores(scores []int32, codes, q []knnWord, norms []int32, mins *[knnTile]int32) {
	for j := range mins {
		mins[j] = 1<<31 - 1
	}
	for len(scores) > 0 {
		var a, b, c, d knnDots4
		for _, word := range q {
			v := codes[:knnTile]
			a = a.add(word, v[:4])
			b = b.add(word, v[4:8])
			c = c.add(word, v[8:12])
			d = d.add(word, v[12:16])
			codes = codes[knnTile:]
		}
		a.distances(scores, norms, mins[:])
		b.distances(scores[4:], norms[4:], mins[4:])
		c.distances(scores[8:], norms[8:], mins[8:])
		d.distances(scores[12:], norms[12:], mins[12:])
		scores = scores[knnTile:]
		norms = norms[knnTile:]
	}
}

func knnBlockMasks(masks []uint64, scores []int32, limit int32) {
	var zero knnDots4
	for t := range masks {
		n := scores[:knnTile]
		masks[t] = zero.mask(n[:4], limit) | zero.mask(n[4:8], limit)<<16 | zero.mask(n[8:12], limit)<<32 | zero.mask(n[12:], limit)<<48
		scores = scores[knnTile:]
	}
}

func packKNNPrefix(_ []knnWord, _, _ []float64, _ float64) (int, int32, float64) { return 0, 0, 0 }

func knnRangePrefix(_, _, _ []float64) int { return 0 }

func knnProjectionPrefix(_, _, _ []float64) (int, float64) { return 0, 0 }

func (*packedKNN) useTriples() bool                               { return false }
func (*packedKNN) nearestThree(_ [][]float64, _ *knnScratch) bool { return false }

func packQueryPrefix(_ []knnWord, _, _ []float64, _ float64) (int, int32, float64) { return 0, 0, 0 }

func (*packedKNN) tryCommonIndex(_ int, _ []float64, _ float64) bool { return false }
