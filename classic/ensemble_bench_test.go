package classic

import (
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
