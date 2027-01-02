package classic

import (
	"encoding/binary"
	"math"
	"math/bits"

	"github.com/jxsl13/goai/internal/parallel"
)

// Binary L1 and squared L2 distances are exact integer bit counts.
// Use the same squared radius as dist, including at rounded boundaries.
func (m *DBSCAN) fitBinary(x [][]float64, labels []int, eps2 float64) bool {
	radius := eps2
	if m.cfg.metric == DBSCANManhattan {
		radius = m.cfg.eps
	}
	if math.IsNaN(radius) {
		return false
	}
	codes := packBinaryRows(x)
	if codes == nil {
		return false
	}
	n, d := len(x), len(x[0])
	p := binaryRadius{codes: codes, words: len(codes) / n, limit: int(min(radius, float64(d)))}
	if p.limit == 0 {
		m.binaryDuplicates(p, labels)
		return true
	}
	p.index(n, d)
	var neighbors [][]uint16
	var seen []uint64
	if p.heads != nil {
		// The bucket cost bound limits all candidate lists together to
		// fewer than 128*n entries. Keep only the core lists.
		neighbors = make([][]uint16, n)
		// Assign blocks to bound the number of per-worker stamp arrays.
		const block = 256
		parallel.Rows((n+block-1)/block, func(lo, hi int) {
			lo, hi = lo*block, min(n, hi*block)
			marks := make([]uint32, n)
			buf := make([]uint16, 0, 16*(hi-lo))
			for i := lo; i < hi; i++ {
				if cap(buf) < 16 {
					buf = make([]uint16, 0, 1024)
				}
				list := p.matches(i, marks, buf[:0])
				if len(list) >= m.cfg.minSamples {
					m.core[i] = true
					neighbors[i] = list[:len(list):len(list)]
					buf = list[len(list):]
				} else {
					buf = list[:0]
				}
			}
		})
	} else {
		// Cache short lists while counting. Long lists are streamed
		// on demand, bounding storage even in dense clusters.
		const cache = 32
		var storage []uint16
		if n >= 256 && n <= 65536 && m.cfg.minSamples <= cache && !m.denseSample(x, eps2) {
			neighbors = make([][]uint16, n)
			storage = make([]uint16, n*cache)
		}
		parallel.Rows(n, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				if storage == nil {
					m.core[i] = m.cfg.minSamples == 1 || p.scan(i, m.cfg.minSamples, nil, nil)
					continue
				}
				list := storage[i*cache : i*cache : (i+1)*cache]
				overflow := p.scan(i, cache+1, nil, func(j int) { list = append(list, uint16(j)) })
				m.core[i] = overflow || len(list) >= m.cfg.minSamples
				if !overflow {
					neighbors[i] = list
				}
			}
		})
		seen = make([]uint64, (n+knnTile-1)/knnTile)
	}
	remaining := n
	var stack []int
	id := 0
	for seed := range labels {
		if !m.core[seed] || labels[seed] != DBSCANLabelNoise {
			continue
		}
		labels[seed] = id
		remaining--
		stack = append(stack, seed)
		for len(stack) > 0 && remaining > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			emit := func(j int) {
				if labels[j] == DBSCANLabelNoise {
					labels[j] = id
					remaining--
					if m.core[j] {
						stack = append(stack, j)
					}
				}
			}
			if neighbors != nil && neighbors[i] != nil {
				for _, j := range neighbors[i] {
					emit(int(j))
				}
			} else {
				p.scan(i, 0, seen, emit)
			}
		}
		id++
	}
	return true
}

// Below distance one each distinct code is either a whole cluster or
// noise. Number clusters by first occurrence, independent of map order.
func (m *DBSCAN) binaryDuplicates(p binaryRadius, labels []int) {
	first := make(map[string]int)
	count := make([]int, len(labels))
	buf := make([]byte, 8*p.words)
	for i := range labels {
		for j, v := range p.codes[i*p.words:][:p.words] {
			binary.LittleEndian.PutUint64(buf[8*j:], v)
		}
		root, ok := first[string(buf)]
		if !ok {
			root = i
			first[string(buf)] = i
		}
		count[root]++
		labels[i] = root
	}
	m.labelDuplicates(count, labels)
}

func (m *DBSCAN) labelDuplicates(count, labels []int) {
	id := 0
	for i, root := range labels {
		if count[root] < m.cfg.minSamples {
			labels[i] = DBSCANLabelNoise
			continue
		}
		m.core[i] = true
		if i == root {
			labels[i] = id
			id++
		} else {
			labels[i] = labels[root]
		}
	}
}

type binaryRadius struct {
	codes          []uint64
	words, limit   int
	heads, links   []uint32
	buckets, width int
}

// Within radius r at least one of r+1 disjoint blocks must match.
// Hash collisions add candidates only. Abandon the index if buckets
// become too crowded for this filter to pay off.
func (p *binaryRadius) index(n, d int) {
	parts := p.limit + 1
	if parts > 16 || d/parts < 16 || n > 65536 {
		return
	}
	width := 16
	if d/parts >= 32 {
		width = 32
	}
	if d/parts >= 64 {
		width = 64
	}
	buckets := 1 << bits.Len(uint(n-1))
	heads, links := make([]uint32, buckets*parts), make([]uint32, n*parts)
	size := make([]int, buckets)
	p.width, p.buckets = width, buckets
	var cost int64
	for part := range parts {
		clear(size)
		for i := range n {
			h := p.bucket(i, part)
			size[h]++
			cost += int64(size[h])
			if cost > int64(n)*64 {
				return
			}
			j := part*buckets + h
			links[part*n+i] = heads[j]
			heads[j] = uint32(i + 1)
		}
	}
	p.heads, p.links = heads, links
}

func (p *binaryRadius) bucket(i, part int) int {
	offset := part * p.width
	v := p.codes[i*p.words+offset/64] >> uint(offset%64)
	v &= (uint64(1) << uint(p.width)) - 1
	return int((v * 0x9e3779b97f4a7c15) >> bits.LeadingZeros64(uint64(p.buckets-1)))
}

func (p *binaryRadius) matches(i int, seen []uint32, dst []uint16) []uint16 {
	q := p.codes[i*p.words:][:p.words]
	n := len(p.codes) / p.words
	for part := 0; part <= p.limit; part++ {
		head := p.heads[part*p.buckets+p.bucket(i, part)]
		for head != 0 {
			j := int(head) - 1
			head = p.links[part*n+j]
			if seen[j] == uint32(i+1) {
				continue
			}
			seen[j] = uint32(i + 1)
			row := p.codes[j*p.words:][:p.words]
			distance := 0
			for k, v := range q {
				distance += bits.OnesCount64(row[k] ^ v)
				if distance > p.limit {
					break
				}
			}
			if distance <= p.limit {
				dst = append(dst, uint16(j))
			}
		}
	}
	return dst
}

// With need>0, stop at the core threshold or cache overflow. Any
// outputs from an incomplete scan are discarded by the caller.
// During expansion skip edges already discovered by earlier scans.
func (p *binaryRadius) scan(i, need int, seen []uint64, emit func(int)) bool {
	q := p.codes[i*p.words:][:p.words]
	n := len(p.codes) / p.words
	var scores [512]int32
	var masks [512 / knnTile]uint64
	for start := 0; start < n; start += len(scores) {
		count := min(n-start, len(scores))
		binaryCounts(scores[:count], p.codes[start*p.words:], q)
		tiles := (count + knnTile - 1) / knnTile
		knnBlockMasks(masks[:tiles], scores[:], int32(p.limit))
		if tail := count % knnTile; tail != 0 {
			masks[tiles-1] &= (uint64(1) << (4 * tail)) - 1
		}
		for t, v := range masks[:tiles] {
			v &= 0x1111111111111111
			if need > 0 {
				need -= bits.OnesCount64(v)
				if need <= 0 {
					return true
				}
				if emit == nil {
					continue
				}
			} else {
				idx := start/knnTile + t
				v &^= seen[idx]
				seen[idx] |= v
			}
			for ; v != 0; v &= v - 1 {
				emit(start + t*knnTile + bits.TrailingZeros64(v)/4)
			}
		}
	}
	return false
}
