package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestTIESRadixCutoff(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 31))
	for _, n := range []int{2047, 2048, 8193} {
		v := make([]float64, n)
		for i := range v {
			switch i % 5 {
			case 0:
				v[i] = math.Copysign(0, -1)
			case 1:
				v[i] = math.Float64frombits(0x3ff0000000000000 + uint64(i%13))
			case 2:
				v[i] = -math.SmallestNonzeroFloat64 * float64(i)
			case 3:
				v[i] = math.Inf(-1)
			case 4:
				v[i] = math.Ldexp(rng.Float64()-.5, rng.IntN(2000)-1000)
			}
		}
		for _, k := range []int{0, 1, n / 3, n / 2, 3 * n / 4, n - 1, n} {
			got, want := trimTopK(v, k), refTrim(v, k)
			slicesBitEqual(t, got, want, "cutoff")
		}
		v[n/2] = math.NaN()
		got, want := trimTopK(v, n/2), append([]float64(nil), v...)
		trimIndexed(want, n/2)
		slicesBitEqual(t, got, want, "NaN comparator")
	}
}

func TestTIESOrderedMerge(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(dt.String(), func(t *testing.T) {
			fixture := func(seed uint64) *tensor.Tensor {
				x := tensor.Randn(dt, seed, tensor.Shape{131, 263})
				y, err := x.Slice(1, 1, 262)
				if err != nil {
					t.Fatal(err)
				}
				z, err := y.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				return z
			}
			b := fixture(11)
			models := [][]*tensor.Tensor{{fixture(12)}, {fixture(15)}, {fixture(22)}, {fixture(44)}}
			for _, density := range []float64{.2, 1} {
				got, err := TIESMerge([]*tensor.Tensor{b}, models, density, .9)
				if err != nil {
					t.Fatal(err)
				}
				n := b.Numel()
				vectors := make([][]float64, len(models))
				for m, model := range models {
					v := make([]float64, n)
					for i := range v {
						v[i] = model[0].AtF64(i/131, i%131) - b.AtF64(i/131, i%131)
					}
					vectors[m] = refTrim(v, int(math.Ceil(float64(n)*density)))
				}
				want := tensor.New(dt, b.Shape())
				for i := range n {
					sum := 0.
					for _, v := range vectors {
						sum += v[i]
					}
					mean := 0.
					if sum != 0 {
						count := 0
						for _, v := range vectors {
							if v[i] != 0 && math.Signbit(v[i]) == math.Signbit(sum) {
								mean += v[i]
								count++
							}
						}
						if count > 0 {
							mean /= float64(count)
						}
					}
					want.SetF64(b.AtF64(i/131, i%131)+.9*mean, i/131, i%131)
					if math.Float64bits(got[0].AtF64(i/131, i%131)) != math.Float64bits(want.AtF64(i/131, i%131)) {
						t.Fatalf("density %v index %d", density, i)
					}
				}
			}
		})
	}
}
