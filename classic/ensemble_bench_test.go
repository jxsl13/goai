package classic

import (
	"encoding/binary"
	"os"
	"strconv"
	"testing"
)

func BenchmarkForestHeldOut(b *testing.B) {
	x, labels, y := ensembleFixture(4000+8192, 20)
	cls := NewRandomForestClassifier(WithNumTrees(100), WithForestMaxDepth(12), WithMaxFeatures(4), WithSeed(17))
	reg := NewRandomForestRegressor(WithNumTrees(100), WithForestMaxDepth(12), WithMaxFeatures(6), WithSeed(17))
	if err := cls.Fit(x[:4000], labels[:4000]); err != nil {
		b.Fatal(err)
	}
	if err := reg.Fit(x[:4000], y[:4000]); err != nil {
		b.Fatal(err)
	}
	b.Run("classify", func(b *testing.B) {
		for b.Loop() {
			if _, err := cls.Predict(x[4000:]); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("regress", func(b *testing.B) {
		for b.Loop() {
			if _, err := reg.Predict(x[4000:]); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkHistogramSetup(b *testing.B) {
	for _, n := range []int{4000, 20000} {
		x, _, _ := ensembleFixture(n, 20)
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			for b.Loop() {
				newHistBuilder(x, n, 20, 3, 1, 255)
			}
		})
	}
}

var histogramCases = []struct {
	name              string
	n, d, bins, depth int
	sample            float64
}{
	{"small", 512, 8, 32, 3, 1},
	{"heldout", 4000, 20, 255, 3, 1},
	{"large", 20000, 20, 256, 3, 1},
	{"wide", 4096, 96, 256, 3, 1},
	{"deep", 4096, 20, 64, 6, .7},
	{"manybins", 2048, 65, 1024, 3, 1},
}

func BenchmarkHistogramFit(b *testing.B) {
	for _, tc := range histogramCases {
		x, labels, y := ensembleFixture(tc.n, tc.d)
		opts := []GBMOption{WithGBMHistogram(tc.bins), WithGBMMaxDepth(tc.depth), WithGBMSubsample(tc.sample), WithGBMSeed(17), WithGBMNEstimators(50)}
		b.Run(tc.name+"/classify", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingClassifier(opts...).Fit(x, labels); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/regress", func(b *testing.B) {
			for b.Loop() {
				if err := NewGradientBoostingRegressor(opts...).Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Compare training losses and independent query results across builds,
// including inputs large enough to exercise both parallel splits.
func TestHistogramSnapshot(t *testing.T) {
	path := os.Getenv("GBM_SNAPSHOT")
	if path == "" {
		t.Skip("set GBM_SNAPSHOT for cross-build checks")
	}
	out, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	for _, tc := range histogramCases {
		x, labels, y := ensembleFixture(tc.n+515, tc.d)
		opts := []GBMOption{WithGBMHistogram(tc.bins), WithGBMMaxDepth(tc.depth), WithGBMSubsample(tc.sample), WithGBMSeed(17), WithGBMNEstimators(50)}
		c := NewGradientBoostingClassifier(opts...)
		r := NewGradientBoostingRegressor(opts...)
		if err := c.Fit(x[:tc.n], labels[:tc.n]); err != nil {
			t.Fatal(err)
		}
		if err := r.Fit(x[:tc.n], y[:tc.n]); err != nil {
			t.Fatal(err)
		}
		prob, err := c.PredictProba(x[tc.n:])
		if err != nil {
			t.Fatal(err)
		}
		pred, err := r.Predict(x[tc.n:])
		if err != nil {
			t.Fatal(err)
		}
		for _, values := range [][]float64{c.trainLoss, r.trainLoss, prob, pred} {
			if err := binary.Write(out, binary.LittleEndian, values); err != nil {
				t.Fatal(err)
			}
		}
	}
}
