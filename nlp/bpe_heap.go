package nlp

import (
	"math"
	"slices"
)

type bpeHeapItem struct{ rank, pos, end int }

type bpeLink struct {
	prev, next int
	rank       int // rank of the last merge at this position, also the GPT-2 token ID
}

type bpeHeapScratch struct {
	links []bpeLink
	heap  bpeHeap
}

// merge returns the surviving spans as a linked list ending at m.
// rank receives the start, split and end indices of two adjacent symbols.
// Each merge removes a boundary, so a surviving pair can only grow.
func (scratch *bpeHeapScratch) merge(m int, rank func(i, j, k int) int) []bpeLink {
	links := slices.Grow(scratch.links[:0], m+1)[:m+1]
	scratch.links = links
	for i := range links {
		links[i] = bpeLink{prev: i - 1, next: i + 1}
	}
	h := slices.Grow(scratch.heap[:0], m)
	for i := 0; i < m-1; i++ {
		if r := rank(i, i+1, i+2); r != math.MaxInt {
			h = append(h, bpeHeapItem{r, i, i + 2})
		}
	}
	h.init()
	pushPair := func(i int) {
		j := links[i].next
		if j < m {
			end := links[j].next
			if r := rank(i, j, end); r != math.MaxInt {
				h.push(bpeHeapItem{r, i, end})
			}
		}
	}
	for len(h) > 0 {
		p := h.pop()
		i, j := p.pos, links[p.pos].next
		// An absorbed start points to the sentinel. If either symbol
		// grew, its pair now ends farther right or has no partner.
		if j >= m || links[j].next != p.end {
			continue
		}
		links[i].next, links[p.end].prev = p.end, i
		links[i].rank = p.rank
		links[j].next = m
		if prev := links[i].prev; prev >= 0 {
			pushPair(prev)
		}
		pushPair(i)
	}
	scratch.heap = h
	return links
}

// Both BPE encoders merge by lowest rank, breaking ties left to right.
type bpeHeap []bpeHeapItem

func (a bpeHeapItem) before(b bpeHeapItem) bool {
	return a.rank < b.rank || a.rank == b.rank && a.pos < b.pos
}

// Build the initial heap in linear time from all eligible neighbours.
func (h bpeHeap) init() {
	for i := len(h)/2 - 1; i >= 0; i-- {
		h.down(i, h[i])
	}
}

func (h *bpeHeap) push(item bpeHeapItem) {
	a := append(*h, item)
	i := len(a) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if !item.before(a[parent]) {
			break
		}
		a[i] = a[parent]
		i = parent
	}
	a[i] = item
	*h = a
}

func (h *bpeHeap) pop() bpeHeapItem {
	a := *h
	top := a[0]
	last := len(a) - 1
	*h = a[:last]
	if last > 0 {
		a[:last].down(0, a[last])
	}
	return top
}

// Move one child up per level and write the displaced item just once.
func (h bpeHeap) down(i int, item bpeHeapItem) {
	for i < len(h)/2 {
		child := 2*i + 1
		if child+1 < len(h) && h[child+1].before(h[child]) {
			child++
		}
		if !h[child].before(item) {
			break
		}
		h[i] = h[child]
		i = child
	}
	h[i] = item
}
