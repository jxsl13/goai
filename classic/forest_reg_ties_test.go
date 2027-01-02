package classic

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestRegForestSparseTieOrder(t *testing.T) {
	const n = 257
	x, y := gmmRows(n, 4), make([]float64, n)
	for i, row := range x {
		y[i] = 1e6 + float64(i%13)/7
		row[0] = float64(i%5 - 2)
		if i%7 == 0 {
			row[0] = math.Copysign(0, -1)
		}
		row[1] = float64(1 + i%3)
		row[2] = -row[1]
		row[3] = float64(i%3 - 1)
	}
	train := regTreeCSR(x)
	rng := rand.New(rand.NewPCG(719, 330))
	for _, dense := range []bool{false, true} {
		cols := newForestColumns(train)
		var source [][]float64
		if dense {
			source = x
		} else {
			cols.negative = csrNegativeZeros(train)
		}
		cfg := defaultTreeConfig(true)
		cfg.maxFeatures = 2
		r := cols.regBuilder(cfg, source, y, train)
		for _, size := range []int{32, 33, 127, n} {
			idx := make([]int, size)
			clear(r.counts)
			for i := range idx {
				idx[i] = rng.IntN(size / 2)
				r.counts[idx[i]]++
			}
			for f := range train.Cols {
				want := slices.Clone(idx)
				slices.SortStableFunc(want, func(i, j int) int {
					a, b := x[i][f], x[j][f]
					if a == 0 && b == 0 {
						return cmp.Compare(math.Float64bits(b), math.Float64bits(a))
					}
					return cmp.Compare(a, b)
				})
				best := cartSparseSplit{cost: math.Inf(1)}
				r.exact(idx, cols.column(f), &best)
				for j, id := range want {
					e := r.replay.order[j]
					if int(e.row) != id || math.Float64bits(e.value) != math.Float64bits(x[id][f]) {
						t.Fatalf("dense=%t n=%d feature=%d draw=%d got %+v want row %d", dense, size, f, j, e, id)
					}
				}
			}
		}
		r.release()
	}
}

func TestRegForestSparseSingletons(t *testing.T) {
	for _, name := range []string{"topics", "quantized", "noisy"} {
		x, y, _, _ := (sparseRegCase{name, 2048, 128, 6, 14}).data()
		train := regTreeCSR(x)
		cols := newForestColumns(train)
		cols.negative = csrNegativeZeros(train)
		cfg := defaultTreeConfig(true)
		cfg.maxFeatures = 42
		cfg.maxDepth = 14
		r := cols.regBuilder(cfg, nil, y, train)
		single := r.single
		rng := rand.New(rand.NewPCG(799, 221))
		for trial := range 5 {
			idx := make([]int, len(y))
			for i := range idx {
				idx[i] = rng.IntN(len(y))
			}
			seed := rng.Uint64()
			r.single = nil
			want := r.build(slices.Clone(idx), seed)
			state := r.rng.state
			r.single = single
			got := r.build(idx, seed)
			if !slices.Equal(got, want) || r.rng.state != state {
				t.Fatalf("%s trial %d changed tree or draw sequence", name, trial)
			}
		}
		r.release()
	}
}
