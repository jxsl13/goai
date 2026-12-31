package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"testing"
)

func TestSVCWorkingScans(t *testing.T) {
	rng := rand.New(rand.NewPCG(719, 92))
	for _, n := range []int{0, 1, 7, 8, 16, 63, 64, 65, 127, 128, 129, 513, 2049} {
		sets := make([]svcSMOBlock, (n+63)/64)
		e, d, k := make([]float64, n), make([]float64, n), make([]float64, n)
		for trial := range 64 {
			clear(sets)
			for i := range n {
				sets[i/64].set(i, uint8(rng.IntN(4)))
				e[i], d[i], k[i] = rng.NormFloat64(), rng.Float64(), rng.Float64()
				switch trial {
				case 0:
					clear(sets)
				case 1:
					e[i], d[i], k[i] = 1, 1, 1
				case 2:
					e[i] = math.Inf(1)
				case 3:
					e[i] = math.Inf(-1)
				case 4:
					if i%7 == 0 {
						e[i] = math.NaN()
					}
				case 5:
					if i%3 == 0 {
						k[i] = math.NaN()
					}
				case 6:
					e[i] = math.Round(e[i])
				}
			}
			a, u := svcWorkingSetMin(sets, e)
			wantA, wantU := svcWorkingSetMinScalar(sets, e)
			if a != wantA || math.Float64bits(u) != math.Float64bits(wantU) {
				t.Fatalf("n=%d trial=%d minimum %d %g want %d %g", n, trial, a, u, wantA, wantU)
			}
			for _, up := range []float64{u, -1, 0, 1} {
				b, v, z := svcWorkingPartner(sets, e, d, k, 1, up)
				wantB, wantV, wantZ := svcWorkingPartnerScalar(sets, e, d, k, 1, up)
				if b != wantB || math.Float64bits(v) != math.Float64bits(wantV) || math.Float64bits(z) != math.Float64bits(wantZ) {
					t.Fatalf("n=%d trial=%d partner %d %g %g want %d %g %g", n, trial, b, v, z, wantB, wantV, wantZ)
				}
			}
		}
	}
}

func TestSVCGradientOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(22, 51))
	for n := 1; n <= 137; n++ {
		a, b, e := make([]float64, n), make([]float64, n), make([]float64, n+2)
		for i := range n {
			a[i], b[i], e[i+1] = rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()
		}
		want := slices.Clone(e)
		x, y := rng.NormFloat64(), rng.NormFloat64()
		for i := range n {
			want[i+1] += x*a[i] + float64(y*b[i])
		}
		dst := e[1 : n+1]
		for i := svcGradientPrefix(dst, a, b, x, y); i < n; i++ {
			dst[i] += x*a[i] + float64(y*b[i])
		}
		if !slices.Equal(e, want) {
			t.Fatalf("n=%d pair update", n)
		}
		svcAddColumn(dst, a, y)
		for i := range n {
			want[i+1] += y * a[i]
		}
		if !slices.Equal(e, want) {
			t.Fatalf("n=%d single update", n)
		}
	}
}

func TestSVCColumnReuse(t *testing.T) {
	var wg sync.WaitGroup
	for id := range 6 {
		wg.Go(func() {
			for _, n := range []int{127, 128, 389, 1025, 4096, 8192, 8193} {
				var storage svcColumns
				cols := make([][]float64, 19)
				for i := range cols {
					col := storage.alloc(n)
					if len(col) != n || cap(col) != n {
						t.Errorf("n=%d column length or capacity", n)
						return
					}
					for j, v := range col {
						if v != 0 {
							t.Errorf("n=%d dirty storage", n)
							return
						}
						col[j] = float64(id*100 + i + 1)
					}
					cols[i] = col
				}
				for i, col := range cols {
					for _, v := range col {
						if v != float64(id*100+i+1) {
							t.Errorf("n=%d aliased storage", n)
							return
						}
					}
				}
				storage.release()
			}
		})
	}
	wg.Wait()
}
