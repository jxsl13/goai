package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Compute the full float64 adjacency independently of packing and
// candidate selection. Seed order fixes shared border ownership.
func checkBinaryDensity(t *testing.T, x [][]float64, eps float64, metric DBSCANMetric, minimum int) {
	t.Helper()
	m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric), WithDBSCANMinSamples(minimum))
	got, err := m.Fit(x)
	if err != nil {
		t.Fatal(err)
	}
	graph := make([][]int, len(x))
	want := make([]int, len(x))
	for i, r := range x {
		want[i] = DBSCANLabelNoise
		for j, q := range x {
			if m.dist(r, q, eps*eps) {
				graph[i] = append(graph[i], j)
			}
		}
		if m.core[i] != (len(graph[i]) >= minimum) {
			t.Fatalf("core index=%d d=%d eps=%g metric=%v minimum=%d", i, len(r), eps, metric, minimum)
		}
	}
	next := 0
	for i := range x {
		if want[i] != DBSCANLabelNoise || len(graph[i]) < minimum {
			continue
		}
		queue := []int{i}
		want[i] = next
		for len(queue) > 0 {
			j := queue[0]
			queue = queue[1:]
			if len(graph[j]) >= minimum {
				for _, v := range graph[j] {
					if want[v] == DBSCANLabelNoise {
						want[v] = next
						queue = append(queue, v)
					}
				}
			}
		}
		next++
	}
	if !slices.Equal(got, want) {
		t.Fatalf("labels d=%d eps=%g metric=%v minimum=%d", len(x[0]), eps, metric, minimum)
	}
}

func TestBinaryDensityBoundaries(t *testing.T) {
	for _, d := range []int{32, 63, 64, 65, 127, 129, 257, 512} {
		x := binaryDensityCase{"", 143, d, 14, 1, 1, DBSCANEuclidean}.data()
		x[14] = x[0]
		for _, metric := range []DBSCANMetric{DBSCANManhattan, DBSCANEuclidean} {
			r := 2.
			if metric == DBSCANEuclidean {
				r = math.Sqrt(2)
			}
			for _, eps := range []float64{math.SmallestNonzeroFloat64, math.Nextafter(r, 0), r, math.Nextafter(r, 3), 5.5} {
				checkBinaryDensity(t, x, eps, metric, 5)
			}
		}
	}
}

func TestBinaryDensitySharedBorder(t *testing.T) {
	// The origin touches both tips but is not core. The first tip's
	// cluster must claim it. Constant blocks force the streaming scan.
	for _, n := range []int{513, 529} {
		x := make([][]float64, n)
		for i := range x {
			x[i] = make([]float64, 33)
			if i > 0 {
				x[i][i%2] = 1
			}
			if i > 2 {
				x[i][2+i%2] = 1
			}
		}
		for _, minimum := range []int{1, 4, 256, n} {
			checkBinaryDensity(t, x, 1, DBSCANManhattan, minimum)
		}
		x[37][32] = .25
		checkBinaryDensity(t, x, 1, DBSCANEuclidean, 4)
	}
}

func TestBinaryDensityDisjointBlocks(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 17))
	for _, d := range []int{64, 128, 256, 512} {
		x := make([][]float64, 301)
		for i := range x {
			x[i] = make([]float64, d)
			for j := range x[i] {
				x[i][j] = float64(rng.IntN(2))
			}
		}
		// Three differences leave exactly one matching block. Cycle the
		// matching block and include a point outside the radius.
		for i := 0; i <= 4; i++ {
			r := slices.Clone(x[0])
			for j := range 4 {
				if j != i {
					a := j * min(d/4, 64)
					r[a] = 1 - r[a]
				}
			}
			x[i+1] = r
		}
		p := binaryRadius{codes: packBinaryRows(x), limit: 3}
		p.words = len(p.codes) / len(x)
		p.index(len(x), d)
		if p.heads == nil {
			t.Fatalf("no index d=%d", d)
		}
		got := p.matches(0, make([]uint32, len(x)), nil)
		slices.Sort(got)
		if !slices.Equal(got, []uint16{0, 1, 2, 3, 4}) {
			t.Fatalf("matches %v", got)
		}
		checkBinaryDensity(t, x, 3, DBSCANManhattan, 4)
	}
}

func TestBinaryDensityScanCache(t *testing.T) {
	// Mix a component larger than the cache with short lists and noise.
	// The final partial word must not count padding as additional samples.
	x := binaryDensityCase{"", 531, 67, 531, 0, 1, DBSCANManhattan}.data()
	for i := 1; i < 45; i++ {
		x[i] = x[0]
	}
	for i := 46; i < 77; i++ {
		x[i] = x[45]
	}
	for i := 78; i < 110; i++ {
		x[i] = x[77]
	}
	for _, minSamples := range []int{1, 7, 32, 33} {
		checkBinaryDensity(t, x, 8, DBSCANManhattan, minSamples)
	}
}
