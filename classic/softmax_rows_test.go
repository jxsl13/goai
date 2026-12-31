package classic

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSoftmaxPackedHessian(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 17))
	const k = 4
	for _, m := range []int{1, 2, 3, 4, 5, 7, 8, 9, 16, 19, 32, 65} {
		for _, n := range []int{1, 3, 4, 5, 11, 16, 31} {
			stride := (m + 3) &^ 3
			x, probs := make([]float64, n*stride), make([]float64, n*k)
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			for i := range probs {
				probs[i] = rng.Float64() / k
			}
			offsets := make([]int, m+1)
			for a := range m {
				offsets[a+1] = offsets[a] + stride - (a &^ 3)
			}
			grams := make([]float64, offsets[m]*(k-1)*k/2)
			p := m * (k - 1)
			h := make([][]float64, p)
			for i := range h {
				h[i] = make([]float64, p)
				for j := range h[i] {
					h[i][j] = math.NaN()
				}
			}
			q := 0
			for c := 0; c < k-1; c++ {
				for j := c; j < k-1; j++ {
					for a := 0; a < m; a += 3 {
						softmaxGramPair(grams[q*offsets[m]:], offsets, x, stride, probs, k, a, min(m, a+3), c, j)
					}
					q++
				}
			}
			invN := 1 / float64(n)
			softmaxHessian(h, grams, offsets, k-1, invN, 1e-8)
			// Simulate a partially overwritten factor before the next damping retry.
			for i := range h {
				clear(h[i])
			}
			eps := 1e-8
			for range 4 {
				eps *= 10
			}
			softmaxHessian(h, grams, offsets, k-1, invN, eps)
			for i := range p {
				for j := 0; j <= i; j++ {
					a, b := j/(k-1), i/(k-1)
					c, e := j%(k-1), i%(k-1)
					var sum float64
					for r := range n {
						u, v := probs[r*k+c], probs[r*k+e]
						w := -u * v
						if c == e {
							w += u
						}
						wa := w * x[r*stride+a]
						sum += wa * x[r*stride+b]
					}
					sum *= invN
					if i == j {
						prev := 0.
						for z := 1e-8; z <= eps; z *= 10 {
							sum += z - prev
							prev = z
						}
					}
					if h[i][j] != sum {
						t.Fatalf("m=%d n=%d H[%d,%d]=%g want %g", m, n, i, j, h[i][j], sum)
					}
				}
			}
		}
	}
}

func TestSoftmaxOutputRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(57, 21))
	for _, k := range []int{1, 2, 3, 4, 5, 6, 7, 8, 17, 64, 65} {
		const d = 13
		m := SoftmaxRegression{W: tensor.New(tensor.F64, tensor.Shape{d, k}), B: tensor.New(tensor.F64, tensor.Shape{k})}
		for i := range m.W.Storage().F64() {
			m.W.Storage().F64()[i] = rng.NormFloat64()
		}
		for i := range m.B.Storage().F64() {
			m.B.Storage().F64()[i] = rng.NormFloat64()
		}
		x := make([][]float64, 131)
		for i := range x {
			x[i] = make([]float64, d)
			for j := range x[i] {
				x[i][j] = rng.NormFloat64()
			}
		}
		x[0][0] = 1e4
		got, err := m.PredictProba(x)
		if err != nil {
			t.Fatal(err)
		}
		for i, row := range x {
			want := make([]float64, k)
			high := math.Inf(-1)
			for c := range k {
				for j, v := range row {
					want[c] += v * m.W.AtF64(j, c)
				}
				want[c] += m.B.AtF64(c)
				high = max(high, want[c])
			}
			var sum float64
			for c := range k {
				want[c] = math.Exp(want[c] - high)
				sum += want[c]
			}
			if cap(got[i]) != k {
				t.Fatal("probability row capacity")
			}
			for c := range k {
				if !(math.Abs(got[i][c]-want[c]/sum) < 1e-12) {
					t.Fatalf("k=%d row=%d c=%d", k, i, c)
				}
			}
		}
	}
}
