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

// Exercise multi-batch panels, the lone intercept and unaligned tails.
// Each coefficient is summed independently in the scalar reference.
func TestSoftmaxGramPanels(t *testing.T) {
	rng := rand.New(rand.NewPCG(1235, 419))
	const k = 4
	pairs := [][2]int{{0, 0}, {0, 1}, {2, 2}}
	for _, m := range []int{4, 5, 8, 9, 13, 16, 17, 18, 19, 24, 33, 65, 68} {
		stride := (m + 3) &^ 3
		offsets := make([]int, m+1)
		for a := range m {
			offsets[a+1] = offsets[a] + stride - (a &^ 3)
		}
		for _, n := range []int{15, 16, 63, 64, 65, 131} {
			x, probs := make([]float64, n*stride), make([]float64, n*k)
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			for i := range probs {
				probs[i] = rng.Float64()
			}
			size := offsets[m]
			for _, nw := range []int{1, 3, 11} {
				dst := make([]float64, size*len(pairs)+2)
				for i := range dst {
					dst[i] = math.NaN()
				}
				build := softmaxGramBuilder(dst[1:len(dst)-1], offsets, nil, x, stride, probs, k, pairs, softmaxBands(m, nw), nw)
				build()
				build()
				if !math.IsNaN(dst[0]) || !math.IsNaN(dst[len(dst)-1]) {
					t.Fatal("panel overrun")
				}
				for q, pair := range pairs {
					c, j := pair[0], pair[1]
					for a := range m {
						for b := a; b < m; b++ {
							var want float64
							for i := range n {
								u, v := probs[i*k+c], probs[i*k+j]
								w := -u * v
								if c == j {
									w += u
								}
								want += (w * x[i*stride+a]) * x[i*stride+b]
							}
							if got := dst[1+q*size+offsets[a]+b-(a&^3)]; got != want {
								t.Fatalf("m=%d n=%d workers=%d pair=%v entry=%d,%d got %g want %g", m, n, nw, pair, a, b, got, want)
							}
						}
					}
				}
			}
		}
	}
}

func TestSoftmaxTrainingPanels(t *testing.T) {
	rng := rand.New(rand.NewPCG(44, 8))
	for _, k := range []int{2, 3, 5} {
		for _, m := range []int{8, 9, 15, 16, 17, 33, 65} {
			stride := (m + 3) &^ 3
			const n = 19
			x, theta := make([]float64, n*stride), make([]float64, m*(k-1))
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			for i := range theta {
				theta[i] = rng.NormFloat64()
			}
			y, prob := make([]int, n), make([]float64, n*k)
			for i := range y {
				y[i] = rng.IntN(k)
			}
			for i := range prob {
				prob[i] = rng.Float64()
			}
			dst := make([]float64, 4*k)
			softmaxTrain4(dst, x, theta, stride, m, k)
			for i := range 4 {
				for c := range k - 1 {
					var want float64
					for j, v := range x[i*stride:][:m] {
						want += v * theta[j*(k-1)+c]
					}
					if got := dst[i*k+c]; got != want {
						t.Fatalf("k=%d m=%d logit %d,%d got %g want %g", k, m, i, c, got, want)
					}
				}
			}
			for c := range k - 1 {
				got, want := make([]float64, m), make([]float64, m)
				softmaxGradient(got, x, prob, y, stride, k, c, true)
				softmaxGradient(want, x, prob, y, stride, k, c, false)
				for j, v := range want {
					if got[j] != v {
						t.Fatalf("k=%d m=%d gradient %d,%d got %g want %g", k, m, j, c, got[j], v)
					}
				}
			}
		}
	}
}
