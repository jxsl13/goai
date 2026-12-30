package nn_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Reproduce the original scalar scan, including the ascending feature
// order and comparison semantics for NaN, signed zero, and negative scale.
func qkProbeOracle(q, k *tensor.Tensor, heads int, scale float64, causal bool) []float64 {
	peaks := make([]float64, heads)
	d := q.Shape()[1] / heads
	for h := range heads {
		peak := math.Inf(-1)
		for i := range q.Shape()[0] {
			end := k.Shape()[0]
			if causal {
				end = min(end, i+1)
			}
			for j := range end {
				var s float64
				for f := range d {
					s += q.AtF64(i, h*d+f) * k.AtF64(j, h*d+f)
				}
				if score := s * scale; score > peak {
					peak = score
				}
			}
		}
		peaks[h] = peak
	}
	return peaks
}

func TestQKProbeOrdered(t *testing.T) {
	for _, tc := range []struct {
		q, k, h, d int
		causal     bool
		scale      float64
	}{
		{3, 5, 2, 7, true, 0.125}, {35, 29, 3, 11, false, -0.5},
		{64, 64, 3, 16, true, 0.25}, {65, 97, 2, 19, false, 0.125},
		{99, 67, 3, 32, true, -0.25}, {129, 137, 2, 64, true, 1},
		{67, 1029, 1, 16, false, 0.75}, {1029, 1031, 1, 16, true, 0.5},
		{65, 80, 2, 21, true, 0}, {80, 67, 2, 16, false, math.Copysign(0, -1)},
		{0, 67, 1, 16, true, 1}, {65, 0, 1, 16, false, 1},
	} {
		t.Run(fmt.Sprintf("%dx%dx%d", tc.q, tc.k, tc.d), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(1234, 5678))
			mk := func(rows int) *tensor.Tensor {
				base := tensor.New(tensor.F32, tensor.Shape{rows + 2, tc.h * tc.d})
				s := base.Storage().F32()
				for i := range s {
					s[i] = float32(math.Ldexp(rng.NormFloat64(), rng.IntN(81)-40))
				}
				v, err := base.Slice(0, 1, rows+1)
				if err != nil {
					t.Fatal(err)
				}
				return v
			}
			q, k := mk(tc.q), mk(tc.k)
			want := qkProbeOracle(q, k, tc.h, tc.scale, tc.causal)
			got, err := nn.MaxAttentionLogits(q, k, tc.h, tc.scale, tc.causal)
			if err != nil {
				t.Fatal(err)
			}
			for h, v := range want {
				if math.Float64bits(got[h]) != math.Float64bits(v) {
					t.Fatalf("head %d got %.17g want %.17g", h, got[h], v)
				}
			}
		})
	}
}

func TestQKProbeMaskAndPadding(t *testing.T) {
	const rows, cols = 67, 32
	q := tensor.Ones(tensor.F32, tensor.Shape{rows, cols})
	k := tensor.Full(tensor.F32, tensor.Shape{rows + 1, cols}, -1)
	for j := range cols {
		k.SetF64(10000, rows, j)
	}
	k.SetF64(math.NaN(), 0, 0)
	k.SetF64(math.Inf(-1), 1, 0)
	// A partially filled panel must not let a padded zero beat a negative maximum.
	got, err := nn.MaxAttentionLogits(q, k, 2, 1, true)
	if err != nil || got[0] != -16 || got[1] != -16 {
		t.Fatalf("masked score %v, %v", got, err)
	}
	for i := range rows {
		q.SetF64(math.NaN(), i, 0)
	}
	got, err = nn.MaxAttentionLogits(q, k, 2, 1, true)
	if err != nil || !math.IsInf(got[0], -1) || got[1] != -16 {
		t.Fatalf("all-NaN head %v, %v", got, err)
	}
}

func TestQKProbeHalfAndStrided(t *testing.T) {
	const heads, width = 3, 32
	rng := rand.New(rand.NewPCG(42, 19))
	for _, pair := range [][2]tensor.Dtype{{tensor.F16, tensor.F16}, {tensor.BF16, tensor.BF16}, {tensor.F32, tensor.F32}, {tensor.F16, tensor.F32}, {tensor.F32, tensor.BF16}} {
		for _, transposed := range []bool{false, true} {
			mk := func(rows int, dt tensor.Dtype) *tensor.Tensor {
				m, n := rows, heads*width
				if transposed {
					m, n = n, m
				}
				x, err := tensor.New(dt, tensor.Shape{m + 1, n}).Slice(0, 1, m+1)
				if err != nil {
					t.Fatal(err)
				}
				if transposed {
					x, err = x.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				for i := range rows {
					for j := range heads * width {
						x.SetF64(rng.NormFloat64(), i, j)
					}
				}
				return x
			}
			q, k := mk(71, pair[0]), mk(93, pair[1])
			for _, causal := range []bool{true, false} {
				want := qkProbeOracle(q, k, heads, 0.125, causal)
				got, err := nn.MaxAttentionLogits(q, k, heads, 0.125, causal)
				if err != nil {
					t.Fatal(err)
				}
				for h, v := range want {
					if math.Float64bits(got[h]) != math.Float64bits(v) {
						t.Fatalf("%v transpose %t causal %t head %d got %g want %g", pair, transposed, causal, h, got[h], v)
					}
				}
			}
		}
	}
}

func TestQKClipDenseColumns(t *testing.T) {
	const heads, width = 3, 129
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		makeView := func(rows int) (*tensor.Tensor, *tensor.Tensor) {
			x := tensor.New(dt, tensor.Shape{rows + 2, heads * width})
			for i := range x.Numel() {
				x.SetF64(float64(i%239-119)/64, i/(heads*width), i%(heads*width))
			}
			y, err := x.Slice(0, 1, rows+1)
			if err != nil {
				t.Fatal(err)
			}
			return x, y
		}
		q, qw := makeView(2051)
		k, kw := makeView(13)
		peaks := []float64{19, 7, 82}
		const tau = 7.0
		refs := []*tensor.Tensor{q.Cast(dt), k.Cast(dt)}
		for _, ref := range refs {
			for h, p := range peaks {
				if p <= tau {
					continue
				}
				gamma := math.Sqrt(tau / p)
				for i := 1; i < ref.Shape()[0]-1; i++ {
					for j := h * width; j < (h+1)*width; j++ {
						ref.SetF64(ref.AtF64(i, j)*gamma, i, j)
					}
				}
			}
		}
		count, err := nn.QKClip(qw, kw, heads, peaks, tau)
		if err != nil || count != 2 {
			t.Fatalf("%v clipped %d, %v", dt, count, err)
		}
		for n, x := range []*tensor.Tensor{q, k} {
			for i := range x.Shape()[0] {
				for j := range x.Shape()[1] {
					if math.Float64bits(x.AtF64(i, j)) != math.Float64bits(refs[n].AtF64(i, j)) {
						t.Fatalf("%v matrix %d [%d,%d] differs", dt, n, i, j)
					}
				}
			}
		}
	}
}
