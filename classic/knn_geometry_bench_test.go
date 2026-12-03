package classic

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

func BenchmarkKNNIndexGeometry(b *testing.B) {
	for _, tc := range []struct {
		n, d  int
		shape string
	}{
		{512, 20, "uniform"}, {4000, 20, "uniform"}, {4000, 20, "line"},
		{4000, 20, "grid"}, {16384, 20, "blobs"}, {4000, 64, "blobs"},
		{4000, 64, "line"}, {4000, 64, "uniform"}, {4000, 8, "blobs"},
	} {
		x, y := knnGeometryData(tc.n+128, tc.d, tc.shape)
		b.Run(fmt.Sprintf("%d_%d_%s", tc.n, tc.d, tc.shape), func(b *testing.B) {
			fit := func(b *testing.B) *KNNClassifier {
				m := NewKNNClassifier()
				if err := m.Fit(x[:tc.n], y[:tc.n]); err != nil {
					b.Fatal(err)
				}
				return m
			}
			b.Run("Fit", func(b *testing.B) {
				for b.Loop() {
					fit(b)
				}
			})
			b.Run("Predict", func(b *testing.B) {
				m := fit(b)
				for b.Loop() {
					if _, err := m.Predict(x[tc.n:]); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

func knnGeometryData(n, d int, shape string) ([][]float64, []int) {
	if shape == "blobs" {
		return classificationBenchData(n, d, 3)
	}
	rng := rand.New(rand.NewPCG(313, 711))
	x := make([][]float64, n)
	y := make([]int, n)
	for i := range x {
		latent := rng.Float64()
		x[i] = make([]float64, d)
		for j := range x[i] {
			v := rng.Float64()
			switch shape {
			case "line":
				v = latent*float64(1+j%4) + 1e-4*v
			case "grid":
				v = float64(int(v * 4))
			}
			x[i][j] = v
		}
		y[i] = rng.IntN(5)
	}
	return x, y
}
