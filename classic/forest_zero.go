package classic

import (
	"math/bits"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// One scratch block per worker. Only slots selected by present
// belong to this batch, so no input or feature values are retained.
type forestQueryBlock struct {
	votes   []float64
	present []uint64
	slot    []uint16
}

var queryBlockPool sync.Pool

// predictCSRBlocks routes up to 64 rows at once. The caller has
// validated canonical CSR, so each feature occurs at most once in
// each row and its row-local offset fits in uint16 at these widths.
func (f *forest) predictCSRBlocks(x CSR, classes, labels []int, sums []float64) bool {
	n, d, k := len(x.RowPtr)-1, x.Cols, len(classes)
	if n < 64 || d < 64 || d > 4096 || len(f.roots) < 4 || k > 64 || len(x.Values)/n > d/8 {
		return false
	}
	// On large trees many paths can be live at once. Prefer the
	// dense row kernels unless the query is particularly sparse.
	size := float64(len(f.nodes)) / float64(len(f.roots))
	density := float64(len(x.Values)) / float64(n) / float64(d)
	if sums != nil && size > 144 && density > 1.0/128 {
		return false
	}
	if useRowGroups && labels != nil && len(f.roots) >= 16 && d <= 2048 {
		limit := 3.0
		if f.soft != nil {
			limit = 4
		}
		if size*density > limit {
			return false
		}
	}
	work := func(lo, hi int) {
		b, _ := queryBlockPool.Get().(*forestQueryBlock)
		if b == nil {
			b = new(forestQueryBlock)
		}
		b.present = grownTo(b.present, d)
		b.slot = grownTo(b.slot, d*64)
		for block := lo; block < hi; block++ {
			start := block * 64
			stop := min(start+64, n)
			clear(b.present)
			for i := start; i < stop; i++ {
				q := x.row(i)
				for h, j := range q.cols {
					b.present[j] |= 1 << uint(i-start)
					b.slot[j*64+i-start] = uint16(h)
				}
			}
			if sums != nil {
				b.walk(f, nil, nil, sums[start:stop], x.RowPtr[start:stop], x.Values)
			} else {
				b.walk(f, classes, labels[start:stop], nil, x.RowPtr[start:stop], x.Values)
			}
		}
		queryBlockPool.Put(b)
	}
	blocks := (n + 63) / 64
	if serialForest(n, len(f.roots)) {
		work(0, blocks)
	} else {
		parallel.Rows(blocks, work)
	}
	return true
}

func (b *forestQueryBlock) walk(f *forest, classes, out []int, sums []float64, offsets []int, values []float64) {
	k := len(classes)
	type path struct {
		node int
		rows uint64
	}
	// Pending branches own disjoint nonempty row masks, so even
	// arbitrarily deep trees need at most one slot per row.
	var stack [64]path
	b.votes = grownTo(b.votes, len(out)*k)
	votes := b.votes
	clear(votes)
	// Finish each tree before visiting the next one, preserving
	// the addition order for soft votes and regression means.
	for t, root := range f.roots {
		stack[0] = path{root, (uint64(1) << len(offsets)) - 1}
		for top := 1; top > 0; {
			top--
			p, rows := stack[top].node, stack[top].rows
			for f.nodes[p].left != 0 {
				node := f.nodes[p]
				col := int(node.feature)
				left := p + int(node.left)
				// Missing entries compare as zero. Only stored
				// values require individual comparisons.
				hits := rows & b.present[col]
				if hits == 0 {
					p = left
					if node.value < 0 {
						p++
					}
					continue
				}
				right := uint64(0)
				if node.value < 0 {
					right = rows &^ hits
				}
				for ; hits != 0; hits &= hits - 1 {
					i := bits.TrailingZeros64(hits)
					if values[offsets[i]+int(b.slot[col*64+i])] > node.value {
						right |= 1 << i
					}
				}
				p = left
				if right != 0 {
					if right == rows {
						p++
						continue
					}
					stack[top] = path{left + 1, right}
					top++
					rows &^= right
				}
			}
			if sums != nil {
				value := f.nodes[p].value
				for ; rows != 0; rows &= rows - 1 {
					sums[bits.TrailingZeros64(rows)] += value
				}
				continue
			}
			leaf := int(f.nodes[p].value)
			if leaf >= 0 {
				for ; rows != 0; rows &= rows - 1 {
					votes[bits.TrailingZeros64(rows)*k+leaf]++
				}
			} else {
				for _, p := range f.soft[t].distribution(leaf) {
					for mask := rows; mask != 0; mask &= mask - 1 {
						votes[bits.TrailingZeros64(mask)*k+p.class] += p.probability
					}
				}
			}
		}
	}
	for i := range sums {
		sums[i] /= float64(len(f.roots))
	}
	for i := range out {
		out[i] = classes[mostVotes(votes[i*k:][:k])]
	}
}
