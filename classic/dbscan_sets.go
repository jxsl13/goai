package classic

import (
	"encoding/binary"

	"github.com/jxsl13/goai/internal/parallel"
)

// Keep the intersection counts in one byte and the cardinality table bounded.
const maxSetSize = 32

// Binary rows have exact integer L1 and squared L2 distances. For
// two sets of active columns the distance is |A|+|B|-2|A∩B|.
type setRadius struct {
	x CSR
	csrPostings
	limit int
	size  []uint8
	order []int
	end   [maxSetSize + 1]int
}

func (m *DBSCAN) fitSets(x CSR, labels []int) bool {
	n := len(labels)
	if n < 128 || !unitEntries(x.Values) {
		return false
	}
	low, high := maxSetSize, 0
	for i, end := range x.RowPtr[1:] {
		width := end - x.RowPtr[i]
		if width > maxSetSize {
			return false
		}
		low, high = min(low, width), max(high, width)
	}
	radius := m.cfg.eps
	if m.cfg.metric != DBSCANManhattan {
		radius *= radius
	}
	limit := int(min(radius, float64(2*high)))
	if limit >= 2*high {
		clear(labels)
		for i := range m.core {
			m.core[i] = true
		}
		return true
	}
	// Distinct sets of the same size differ at two or more columns.
	if limit == 0 || limit == 1 && low == high {
		if high == 1 && x.Cols <= n {
			m.singletons(x, labels)
		} else {
			m.setDuplicates(x, labels)
		}
		return true
	}
	// Give each observed column a distinct posting list, even when
	// the original feature space is too wide for a direct table.
	if x.Cols > len(x.Values) {
		ids := make(map[int]int)
		cols := make([]int, len(x.Values))
		for j, c := range x.ColInd {
			id, ok := ids[c]
			if !ok {
				id = len(ids)
				ids[c] = id
			}
			cols[j] = id
		}
		x.ColInd, x.Cols = cols, len(ids)
	}
	p := setRadius{x: x, csrPostings: indexCSR(x), limit: limit, size: make([]uint8, n)}
	// A column present in every row never contributes to a difference.
	common := 0
	for _, c := range x.row(0).cols {
		if len(p.list(c)) == n {
			common++
		}
	}
	for i, end := range x.RowPtr[1:] {
		d := end - x.RowPtr[i] - common
		p.size[i] = uint8(d)
		p.end[d]++
	}
	if limit >= 2*(low-common) {
		for i := 1; i < len(p.end); i++ {
			p.end[i] += p.end[i-1]
		}
		p.order = make([]int, n)
		cursor := p.end
		for i, d := range p.size {
			cursor[d]--
			p.order[cursor[d]] = i
		}
	}
	p.cluster(m, labels)
	return true
}

// For at most one active column, column IDs are already dense keys.
// Use one extra bucket for empty rows. Assign IDs in input order.
func (m *DBSCAN) singletons(x CSR, labels []int) {
	counts := make([]int, x.Cols+1)
	for i, end := range x.RowPtr[1:] {
		key := x.Cols
		if x.RowPtr[i] != end {
			key = x.ColInd[end-1]
		}
		counts[key]++
		labels[i] = key
	}
	next := 0
	for i, key := range labels {
		// A negative count encodes a cluster ID already assigned.
		if counts[key] >= m.cfg.minSamples {
			next++
			counts[key] = -next
		}
		m.core[i] = counts[key] < 0
		if m.core[i] {
			labels[i] = -counts[key] - 1
		} else {
			labels[i] = DBSCANLabelNoise
		}
	}
}

func (m *DBSCAN) setDuplicates(x CSR, labels []int) {
	first := make(map[string]int)
	count := make([]int, len(labels))
	var buf [8 * maxSetSize]byte
	for i := range labels {
		row := x.row(i)
		for j, c := range row.cols {
			binary.LittleEndian.PutUint64(buf[8*j:], uint64(c))
		}
		key := buf[:8*len(row.cols)]
		root, ok := first[string(key)]
		if !ok {
			root = i
			first[string(key)] = i
		}
		count[root]++
		labels[i] = root
	}
	m.labelDuplicates(count, labels)
}

func (p *setRadius) guaranteed(i int) int {
	d := p.limit - int(p.size[i])
	if d < 0 || p.order == nil {
		return 0
	}
	return p.end[min(d, maxSetSize)]
}

type setScratch struct {
	hits    []uint8
	touched []int
}

// The sorted prefix already accounts for all rows with |A|+|B|
// within the limit. Every other neighbor must share enough columns.
// Report a row once, on reaching that threshold.
func (p *setRadius) intersections(i int, s *setScratch, need int, labels []int, emit func(int)) bool {
	if s.hits == nil {
		s.hits = make([]uint8, len(p.size))
	}
	ids := s.touched[:0]
	offset := int(p.size[i]) - p.limit
outer:
	for _, c := range p.x.row(i).cols {
		list := p.list(c)
		if len(list) == len(p.size) {
			continue
		}
		for _, j := range list {
			if labels != nil && labels[j] >= 0 {
				continue
			}
			required := (offset + int(p.size[j]) + 1) >> 1
			if required <= 0 {
				continue
			}
			if s.hits[j] == 0 {
				ids = append(ids, j)
			}
			s.hits[j]++
			if int(s.hits[j]) == required {
				if emit != nil {
					emit(j)
				}
				need--
				if need == 0 {
					break outer
				}
			}
		}
	}
	for _, j := range ids {
		s.hits[j] = 0
	}
	s.touched = ids
	return need == 0
}

func (p *setRadius) cluster(m *DBSCAN, labels []int) {
	n := len(labels)
	workers := min(8, (n+511)/512)
	parallel.Rows(workers, func(lo, hi int) {
		var s setScratch
		start := lo*(n/workers) + lo*(n%workers)/workers
		end := hi*(n/workers) + hi*(n%workers)/workers
		for i := start; i < end; i++ {
			need := m.cfg.minSamples - p.guaranteed(i)
			m.core[i] = need <= 0 || m.cfg.minSamples == 1 || p.intersections(i, &s, need, nil, nil)
		}
	})
	var s setScratch
	var stack []int
	id, remaining, covered := 0, n, 0
	for seed := range labels {
		if !m.core[seed] || labels[seed] >= 0 {
			continue
		}
		assign := func(j int) {
			if labels[j] < 0 {
				labels[j] = id
				remaining--
				if m.core[j] {
					stack = append(stack, j)
				}
			}
		}
		assign(seed)
		for len(stack) > 0 && remaining > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			// These prefixes are nested. Every earlier prefix has already
			// received a label and cannot be claimed by a later cluster.
			end := p.guaranteed(i)
			for covered < end {
				assign(p.order[covered])
				covered++
			}
			if remaining > 0 && end < n {
				p.intersections(i, &s, remaining, labels, assign)
			}
		}
		if remaining == 0 {
			return
		}
		id++
	}
}
