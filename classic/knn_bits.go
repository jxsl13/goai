package classic

import (
	"math"
	"math/bits"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
)

// For coordinates in {0,1}, Hamming distance is both the Manhattan
// distance and the squared Euclidean distance. The bounded integer
// counts and their square roots have identical rank and tie order.
const binaryMaxFeatures = 4096

func maybeBinaryRows(x [][]float64) bool {
	n, d := len(x), len(x[0])
	if n < 128 || d < 32 || d > binaryMaxFeatures {
		return false
	}
	// Reject ordinary continuous data before allocating the index.
	for _, i := range [...]int{0, n / 2, n - 1} {
		for _, v := range x[i] {
			if v != 0 && v != 1 {
				return false
			}
		}
	}
	return true
}

func packBinaryRows(x [][]float64) []uint64 {
	if !maybeBinaryRows(x) {
		return nil
	}
	n, d := len(x), len(x[0])
	words := (d + 63) / 64
	if words > 1 && words%2 != 0 {
		words++
	}
	codes := make([]uint64, n*words)
	var invalid atomic.Bool
	pack := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			if !packBinary(codes[i*words:][:words], x[i]) {
				invalid.Store(true)
				return
			}
		}
	}
	if n*d >= 1<<16 {
		parallel.Rows(n, pack)
	} else {
		pack(0, n)
	}
	if invalid.Load() {
		return nil
	}
	return codes
}

func newBinaryKNNSearch(x [][]float64, cfg knnConfig) knnSearch {
	codes := packBinaryRows(x)
	if codes == nil {
		return nil
	}
	n, d := len(x), len(x[0])
	words := len(codes) / n
	// A later continuous query must still use the original metric.
	fallback := sync.OnceValue(func() knnSearch { return newMetricKNNSearch(x, cfg).search })
	return func(q []float64, s *knnScratch) []neighbour {
		var query [binaryMaxFeatures / 64]uint64
		if !packBinary(query[:words], q) {
			return fallback()(q, s)
		}
		s.h.reset(cfg.k)
		// Do not retain an unbounded score array for small neighborhoods.
		if cfg.k >= 64 && (n <= 65536 || cfg.k >= n/8) {
			if cap(s.packedScores) < n {
				s.packedScores = make([]int32, n)
			}
			scores := s.packedScores[:n]
			binaryCounts(scores, codes, query[:words])
			s.binaryRanks(scores, d, cfg.k)
		} else {
			limit := int32(d + 1)
			var buf [512]int32
			for first := 0; first < n; first += len(buf) {
				scores := buf[:min(n-first, len(buf))]
				binaryCounts(scores, codes[first*words:], query[:words])
				for j, dist := range scores {
					// Later indices cannot win a tie at the current cutoff.
					if dist < limit {
						s.h.consider(neighbour{float64(dist), first + j})
						if s.h.full() {
							limit = int32(s.h.worst())
						}
					}
				}
				if limit == 0 {
					break
				}
			}
			s.h.ranked()
		}
		if cfg.metric != KNNManhattan {
			for i, v := range s.h.items {
				s.h.items[i].dist = math.Sqrt(v.dist)
			}
		}
		return s.h.items
	}
}

// Pad the last word and any extra half of a vector with zeros.
func packBinary(dst []uint64, row []float64) bool {
	const one = 0x3ff0000000000000
	first, ok := binaryPackPrefix(dst, row)
	if !ok {
		return false
	}
	var invalid uint64
	for j := first; j < len(dst); j++ {
		if j*64 >= len(row) {
			dst[j] = 0
			continue
		}
		var word uint64
		for i, v := range row[j*64 : min(len(row), j*64+64)] {
			u := math.Float64bits(v)
			bit := (u >> 52) & 1
			// Compare all magnitude bits with the expected encoding, then
			// reject a negative sign on one. Signed zeros are equivalent.
			invalid |= (u^bit*one)<<1 | bit&(u>>63)
			word |= bit << uint(i)
		}
		dst[j] = word
	}
	return invalid == 0
}

func binaryCounts(dst []int32, codes, q []uint64) {
	done := binaryVectorCounts(dst, codes, q)
	dst = dst[done:]
	codes = codes[done*len(q):]
	switch len(q) {
	case 1:
		v := q[0]
		for i, x := range codes[:len(dst)] {
			dst[i] = int32(bits.OnesCount64(x ^ v))
		}
		return
	case 2:
		for i := range dst {
			r := codes[2*i:][:2]
			dst[i] = int32(bits.OnesCount64(r[0]^q[0]) + bits.OnesCount64(r[1]^q[1]))
		}
		return
	}

	for i := range dst {
		sum := 0
		row := codes[:len(q)]
		for j, v := range q {
			sum += bits.OnesCount64(row[j] ^ v)
		}
		dst[i] = int32(sum)
		codes = codes[len(q):]
	}
}

// Stable counting sort writes only the first k entries. Visiting
// training rows in order resolves ties even at the last bucket.
func (s *knnScratch) binaryRanks(scores []int32, d, k int) {
	if cap(s.histogram) < d+1 {
		s.histogram = make([]int, d+1)
	}
	counts := s.histogram[:d+1]
	clear(counts)
	for _, v := range scores {
		counts[v]++
	}
	total := 0
	for i, n := range counts {
		counts[i] = total
		total += n
	}
	out := s.h.items[:k]
	for i, v := range scores {
		if pos := counts[v]; pos < k {
			out[pos] = neighbour{float64(v), i}
			counts[v]++
		}
	}
	s.h.items = out
}
