package classic

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Exercise mixed vector widths and the backend path without including
// the cost of fitting a wide model.
func BenchmarkSoftmaxWidth(b *testing.B) {
	const n, d = 513, 37
	rng := rand.New(rand.NewPCG(442, 67))
	x := make([][]float64, n)
	for i := range x {
		x[i] = make([]float64, d)
		for j := range x[i] {
			x[i][j] = rng.NormFloat64()
		}
	}
	for _, k := range []int{3, 6, 13, 17, 32, 63, 64, 65, 128} {
		m := SoftmaxRegression{W: tensor.New(tensor.F64, tensor.Shape{d, k}), B: tensor.New(tensor.F64, tensor.Shape{k})}
		for i := range m.W.Storage().F64() {
			m.W.Storage().F64()[i] = rng.NormFloat64()
		}
		b.Run(fmt.Sprintf("classes%d", k), func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProba(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
