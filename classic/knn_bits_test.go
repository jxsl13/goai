package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestKNNBinaryRanking(t *testing.T) {
	for _, d := range []int{32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 384, 512, 513, 784, 1024, 3968, 3969, 4096} {
		const n = 137
		tc := binaryCase{"", n, d, 5, 3, 2, KNNEuclidean}
		x, _, q := tc.data()
		clear(q[0])
		for i := range x[0] {
			x[0][i] = 1
		}
		for i := 1; i < 18; i++ {
			x[i] = q[0]
		}
		q[2][1] = math.Copysign(0, -1)
		for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
			for _, k := range []int{1, 5, 63, 64, 100, n} {
				cfg := knnConfig{k: k, metric: metric}
				search := newBinaryKNNSearch(x, cfg)
				if search == nil {
					t.Fatalf("missing binary search d=%d", d)
				}
				var s knnScratch
				for i, r := range q {
					got, want := search(r, &s), nearest(x, r, cfg)
					if !slices.Equal(got, want) {
						t.Fatalf("metric=%d d=%d k=%d row=%d", metric, d, k, i)
					}
				}
			}
		}
	}
}

func TestKNNBinaryReject(t *testing.T) {
	tc := binaryCase{"", 257, 129, 3, 1, 2, KNNEuclidean}
	x, _, _ := tc.data()
	for _, v := range []float64{-1, 2, math.NaN(), math.Inf(1), math.Inf(-1), math.SmallestNonzeroFloat64, math.Nextafter(1, 2), math.Nextafter(1, 0)} {
		x[201][128] = v
		x[202][57] = v
		if newBinaryKNNSearch(x, defaultKNNConfig()) != nil {
			t.Fatalf("accepted %g", v)
		}
	}
}

func TestKNNBinaryMixedQueries(t *testing.T) {
	tc := binaryCase{"", 517, 65, 7, 67, 2, KNNEuclidean}
	x, y, q := tc.data()
	x[7], x[13] = x[0], x[0]
	q[0] = x[0]
	for i := 1; i < len(q); i += 3 {
		q[i][32] = .25
	}
	targets := make([]float64, len(y))
	for i := range targets {
		targets[i] = float64(i%13) - 5
	}
	for _, metric := range []KNNMetric{KNNEuclidean, KNNManhattan} {
		for _, weight := range []KNNWeights{KNNUniform, KNNDistance} {
			for _, k := range []int{7, 128} {
				opts := []KNNOption{WithKNNMetric(metric), WithKNNWeights(weight), WithKNNK(k)}
				m, r := NewKNNClassifier(opts...), NewKNNRegressor(opts...)
				if err := m.Fit(x, y); err != nil {
					t.Fatal(err)
				}
				if err := r.Fit(x, targets); err != nil {
					t.Fatal(err)
				}
				labels, err := m.Predict(q)
				if err != nil {
					t.Fatal(err)
				}
				prob, err := m.PredictProba(q)
				if err != nil {
					t.Fatal(err)
				}
				pred, err := r.Predict(q)
				if err != nil {
					t.Fatal(err)
				}
				for i, row := range q {
					nb := nearest(x, row, m.cfg)
					weights := knnWeightsInto(nb, weight, new(knnScratch))
					var num, den, total float64
					votes := make([]float64, len(m.classes))
					for j, v := range nb {
						num += weights[j] * targets[v.idx]
						den += weights[j]
						votes[m.yi[v.idx]] += weights[j]
					}
					winner := slices.Index(votes, slices.Max(votes))
					for _, v := range votes {
						total += v
					}
					for j := range votes {
						votes[j] /= total
					}
					if pred[i] != num/den || labels[i] != m.classes[winner] || !slices.Equal(prob[i], votes) {
						t.Fatalf("metric=%d weight=%d k=%d row=%d", metric, weight, k, i)
					}
				}
			}
		}
	}
}

func TestBinaryCountsBounds(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 57))
	for _, words := range []int{1, 2, 4, 6, 8, 12, 16, 62, 64} {
		const n = 4103
		codes, q := make([]uint64, n*words), make([]uint64, words)
		for i := range codes {
			codes[i] = rng.Uint64()
		}
		for i := range q {
			q[i] = rng.Uint64()
			codes[i] = ^q[i]
		}
		buf := make([]int32, n+2)
		buf[0], buf[n+1] = -1, -2
		binaryCounts(buf[1:n+1], codes, q)
		if buf[0] != -1 || buf[n+1] != -2 {
			t.Fatal("overrun")
		}
		for i, got := range buf[1 : n+1] {
			var want int32
			for j, v := range q {
				for z := codes[i*words+j] ^ v; z != 0; z &= z - 1 {
					want++
				}
			}
			if got != want {
				t.Fatalf("words=%d i=%d count=%d want %d", words, i, got, want)
			}
		}
	}
}

func TestKNNBinaryPacking(t *testing.T) {
	for _, d := range []int{32, 63, 64, 65, 129, 257, 4096} {
		row := make([]float64, d)
		codes := make([]uint64, 2*((d+127)/128))
		for j := range row {
			row[j] = math.Copysign(0, -1)
			if j%7 == 3 {
				row[j] = 1
			}
		}
		for j := range codes {
			codes[j] = ^uint64(0)
		}
		if !packBinary(codes, row) {
			t.Fatalf("d=%d rejected", d)
		}
		for i := range len(codes) * 64 {
			if (codes[i/64]>>uint(i%64)&1 != 0) != (i < d && row[i] == 1) {
				t.Fatalf("d=%d bit=%d", d, i)
			}
		}
		for i := range min(129, d) {
			v := row[i]
			row[i] = math.Nextafter(1, 0)
			if packBinary(codes, row) {
				t.Fatalf("d=%d invalid coordinate %d accepted", d, i)
			}
			row[i] = v
		}
	}
}
