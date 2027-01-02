package classic

import (
	"cmp"
	"math"
	"slices"
	"testing"
)

func TestRegForestSparseReplay(t *testing.T) {
	const n = 137
	x, y := gmmRows(n, 8), make([]float64, n)
	idx := make([]int, n)
	for i, row := range x {
		y[i] = 1e6 + float64(i%13)/7
		idx[i] = (i * 43) % 103
		v := float64(i + 1)
		row[0] = v
		if i%2 == 0 {
			row[0] = -v
		}
		if i%5 == 0 {
			row[1] = row[0]
			row[2] = -v
			row[3] = v
		}
		if i >= 103 {
			row[4] = v
		}
		row[5] = float64(i % 3)
		row[6] = row[1]
		row[7] = row[1] * 1e-8
	}
	x[1][6] = math.Copysign(0, -1)
	train := regTreeCSR(x)
	columns := newForestColumns(train)
	cfg := defaultTreeConfig(true)
	cfg.maxFeatures = 4
	r := columns.regBuilder(cfg, x, y, train)
	defer r.release()
	for _, i := range idx {
		r.counts[i]++
	}
	for _, minLeaf := range []int{1, 5, 23, 68} {
		r.cfg.minSamplesLeaf = minLeaf
		for f := range train.Cols {
			col := columns.column(f)
			got, want := cartSparseSplit{cost: math.Inf(1)}, cartSparseSplit{cost: math.Inf(1)}
			ok := r.replayColumn(idx, col, &got)
			if ok != (f != 5 && f != 6) {
				t.Fatalf("feature %d replay=%v", f, ok)
			}
			if !ok {
				r.exact(idx, col, &got)
			}
			order := make([]cartEntry, n)
			for j, i := range idx {
				order[j] = cartEntry{row: uint32(i), value: x[i][f]}
			}
			slices.SortStableFunc(order, func(a, b cartEntry) int {
				if a.value == 0 && b.value == 0 {
					return cmp.Compare(math.Float64bits(b.value), math.Float64bits(a.value))
				}
				return cmp.Compare(a.value, b.value)
			})
			r.replay.exactSplit(order, col, &want)
			if got.cost != want.cost || got.threshold != want.threshold || got.cut != want.cut {
				t.Fatalf("feature %d leaf %d: got %+v want %+v", f, minLeaf, got, want)
			}
			if r.replay.masked != nil && !slices.Equal(r.replay.masked, y) {
				t.Fatal("target mask leaked to next column")
			}
		}
	}
}
