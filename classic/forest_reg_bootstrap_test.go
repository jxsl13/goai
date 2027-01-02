package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestRegForestSparseBootstrapRanks(t *testing.T) {
	rng := rand.New(rand.NewPCG(947, 12))
	for _, n := range []int{32, 33, 127, 513} {
		const d = 93
		x, y := gmmRows(n, d), make([]float64, n)
		for i, row := range x {
			y[i] = 1e6 + rng.NormFloat64()
			if i%7 == 0 {
				continue
			}
			for range 8 {
				row[rng.IntN(d)] = float64(rng.IntN(7) - 3)
			}
			row[0] = float64(i % 4)
			row[8] = math.Copysign(0, -1)
			row[11] = float64(i%3) * 1e-7
		}
		a := regTreeCSR(x)
		// Insert explicit positive zeros before the other columns.
		var csr CSR
		csr.Cols = d
		csr.RowPtr = []int{0}
		for i := range n {
			q := a.row(i)
			if len(q.cols) == 0 || q.cols[0] != 0 {
				csr.ColInd = append(csr.ColInd, 0)
				csr.Values = append(csr.Values, 0)
			}
			csr.ColInd = append(csr.ColInd, q.cols...)
			csr.Values = append(csr.Values, q.vals...)
			csr.RowPtr = append(csr.RowPtr, len(csr.Values))
		}
		cfg := defaultTreeConfig(true)
		cfg.maxFeatures = d
		cfg.maxDepth = 9
		for _, dense := range []bool{false, true} {
			train := csr
			var source [][]float64
			if dense {
				source = x
				train = olsCSR(x)
			}
			ranks := rankBootstrap(train)
			w := ranks.worker(n, cfg, dense)
			for trial := range 10 {
				idx := make([]int, n)
				for i := range idx {
					switch trial % 4 {
					case 0:
						idx[i] = n - 1 - i
					case 1:
						idx[i] = 0 // no active values or negative zeros
					case 2:
						idx[i] = rng.IntN(7)
					default:
						idx[i] = rng.IntN(n)
					}
				}
				want := bootstrapRegTree(train, source, y, idx, cfg)
				got := w.build(ranks, train, source, y, idx)
				if !slices.Equal(got, want) {
					t.Fatalf("n=%d dense=%t trial=%d changed bootstrap tree", n, dense, trial)
				}
			}
		}
	}
}
