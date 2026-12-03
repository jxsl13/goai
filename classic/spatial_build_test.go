package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"runtime"
	"slices"
	"sync"
	"testing"
)

func TestPartitionBallMedian(t *testing.T) {
	rng := rand.New(rand.NewPCG(17, 91))
	for _, n := range []int{0, 1, 23, 24, 25, 26, 63, 64, 65, 512} {
		for pattern := range 5 {
			key := make([]float64, n)
			for i := range key {
				switch pattern {
				case 0:
					key[i] = float64(i)
				case 1:
					key[i] = float64(n - i)
				case 2:
					key[i] = float64(min(i, n-i))
				case 3:
					key[i] = float64(rng.IntN(7))
				case 4:
					key[i] = 1
				}
			}
			idx := allIndices(n)
			partitionBallMedian(idx, key)
			want := slices.Clone(key)
			slices.Sort(want)
			ordered := make([]float64, n)
			for i, id := range idx {
				ordered[i] = key[id]
			}
			slices.Sort(ordered[:n/2])
			slices.Sort(ordered[n/2:])
			if !slices.Equal(ordered, want) {
				t.Fatalf("size %d, pattern %d: incorrect median partition", n, pattern)
			}
			slices.Sort(idx)
			for i, id := range idx {
				if i != id {
					t.Fatalf("size %d, pattern %d: lost point %d", n, pattern, i)
				}
			}
		}
	}
}

func TestBallTreeParallelConstruction(t *testing.T) {
	pts, _ := spatialData(2048, 24)
	for i := 1; i < len(pts); i += 5 {
		pts[i] = pts[i-1]
	}
	previous := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(previous)
	for _, metric := range []ballMetric{ballL1, ballL2} {
		runtime.GOMAXPROCS(1)
		serial := buildBallTree(pts, metric)
		runtime.GOMAXPROCS(4)
		parallel := buildBallTree(pts, metric)
		if !reflect.DeepEqual(serial.root, parallel.root) {
			t.Fatalf("metric %v: tree construction changed with worker count", metric)
		}
		query := make([]float64, len(pts[0]))
		for i := 0; i < 16; i++ {
			for j, v := range pts[3*i] {
				query[j] = (v + pts[3*i+2][j]) / 2
			}
			knn := KNNEuclidean
			if metric == ballL1 {
				knn = KNNManhattan
			}
			want := nearest(pts, query, knnConfig{k: 5, metric: knn})
			if got := parallel.kNN(query, 5); !slices.Equal(got, want) {
				t.Fatalf("metric %v, query %d: got %v, want %v", metric, i, got, want)
			}
		}
	}
}

func TestBallTreeUnorderedDistances(t *testing.T) {
	pts, _ := spatialData(1500, 24)
	for _, row := range pts {
		for j := range row {
			row[j] = math.Round(row[j])
		}
	}
	query := slices.Clone(pts[100])
	query[4] = math.NaN()
	for _, trainValue := range []float64{0, math.NaN(), math.Inf(1)} {
		pts[0][0] = trainValue
		current := buildBallTree(pts, ballL2)
		ordered := newBallTree(pts, ballL2, true)
		if trainValue != 0 && current.sorted != nil {
			t.Fatal("expected a full sort for non-finite training data")
		}
		want := ordered.kNN(query, 5)
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				got := current.kNN(query, 5)
				for i := range want {
					if got[i].idx != want[i].idx || math.Float64bits(got[i].dist) != math.Float64bits(want[i].dist) {
						t.Errorf("neighbour %d: got %+v, want %+v", i, got[i], want[i])
					}
				}
			})
		}
		wg.Wait()
	}
}
