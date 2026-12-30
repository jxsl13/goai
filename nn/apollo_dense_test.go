package nn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Reproduce the original serial APOLLO update with a full gradient
// snapshot and independent dot-product projections.
func apolloSerialUpdate(opt *APOLLO, p, g *tensor.Tensor, step int) {
	st := opt.st[0]
	rows, cols := p.Shape()[0], p.Shape()[1]
	if step == 1 || step%opt.Gap == 0 {
		st.seed1, st.seed2 = opt.rng.Uint64(), opt.rng.Uint64()
	}
	rng := rand.New(rand.NewPCG(st.seed1, st.seed2))
	proj := make([][]float64, st.rank)
	std := 1 / math.Sqrt(float64(st.rank))
	for k := range proj {
		proj[k] = make([]float64, min(rows, cols))
		for j := range proj[k] {
			proj[k][j] = rng.NormFloat64() * std
		}
	}
	mat := matAt(g)
	raw := galoreProjectDownRef(mat, proj, st.left)
	upd := make([]float64, len(raw))
	b1c := 1 - math.Pow(opt.Beta1, float64(step))
	b2c := 1 - math.Pow(opt.Beta2, float64(step))
	for i := range raw {
		st.m[i] = opt.Beta1*st.m[i] + (1-opt.Beta1)*raw[i]
		st.v[i] = opt.Beta2*st.v[i] + (1-opt.Beta2)*raw[i]*raw[i]
		upd[i] = (st.m[i] / b1c) / (math.Sqrt(st.v[i]/b2c) + opt.Eps)
	}
	count := max(rows, cols)
	if opt.Mini {
		count = 1
	}
	factors := make([]float64, count)
	for channel := range count {
		var nr, nu float64
		for k := range len(raw) / count {
			i := channel*st.rank + k
			if st.left {
				i = k*count + channel
			}
			nr += raw[i] * raw[i]
			nu += upd[i] * upd[i]
		}
		if nr != 0 {
			factors[channel] = math.Sqrt(nu) / math.Sqrt(nr)
		}
	}
	var sum float64
	for i := range mat {
		for j := range mat[i] {
			ch := i
			if st.left {
				ch = j
			}
			if opt.Mini {
				ch = 0
			}
			mat[i][j] *= factors[ch]
			sum += mat[i][j] * mat[i][j]
		}
	}
	norm := math.Sqrt(sum)
	if opt.Gamma > 0 && st.prev > 0 && norm > opt.Gamma*st.prev {
		clip := opt.Gamma * st.prev / norm
		for i := range mat {
			for j := range mat[i] {
				mat[i][j] *= clip
			}
		}
		norm = opt.Gamma * st.prev
	}
	st.prev = norm
	for i := range mat {
		for j, x := range mat[i] {
			p.SetF64(p.AtF64(i, j)-opt.LR*opt.Scale*x, i, j)
		}
	}
}

func TestAPOLLOMatchesSerial(t *testing.T) {
	for _, tc := range []struct {
		name              string
		m, n, r           int
		weight, grad      tensor.Dtype
		transposed, alias bool
	}{
		{"wide", 128, 512, 16, tensor.F32, tensor.F32, false, false},
		{"tall", 512, 128, 16, tensor.F64, tensor.F64, false, false},
		{"wide_mini", 17, 41, 1, tensor.F64, tensor.F32, false, false},
		{"tall_mini", 43, 19, 1, tensor.F32, tensor.F64, false, false},
		{"strided", 15, 23, 7, tensor.F32, tensor.F32, true, false},
		{"half", 17, 13, 5, tensor.BF16, tensor.F16, false, false},
		{"overlap", 25, 25, 5, tensor.F64, tensor.F64, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, n := tc.m, tc.n
			view := func(dt tensor.Dtype, trans bool) *tensor.Tensor {
				a, b := m, n
				if trans {
					a, b = b, a
				}
				x, err := tensor.New(dt, tensor.Shape{a + 1, b}).Slice(0, 1, a+1)
				if err != nil {
					t.Fatal(err)
				}
				if trans {
					x, err = x.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				}
				return x
			}
			p := view(tc.weight, tc.transposed)
			ref := tensor.New(tc.weight, p.Shape())
			g := view(tc.grad, tc.transposed)
			mode := WithAPOLLORank(tc.r)
			if tc.r == 1 {
				mode = WithAPOLLOMini()
			}
			newOpt := func(w *tensor.Tensor) *APOLLO {
				return NewAPOLLO([]*tensor.Tensor{w}, 0.002, 42, mode, WithAPOLLOGap(3))
			}
			opt, oracle := newOpt(p), newOpt(ref)
			size := tc.r * max(m, n)
			oracle.st[0] = &apolloState{rank: tc.r, left: m <= n, m: make([]float64, size), v: make([]float64, size)}
			rng := rand.New(rand.NewPCG(1234, 5678))
			for i := range m {
				for j := range n {
					x := rng.NormFloat64()
					p.SetF64(x, i, j)
					ref.SetF64(x, i, j)
				}
			}
			for step := 1; step <= 5; step++ {
				if tc.alias {
					var err error
					g, err = p.Transpose(0, 1)
					if err != nil {
						t.Fatal(err)
					}
				} else {
					for i := range m {
						for j := range n {
							x := rng.NormFloat64()
							if step == 2 {
								x *= 128
							}
							if step == 4 || i == 0 || j == 0 {
								x = 0
							}
							g.SetF64(x, i, j)
						}
					}
				}
				// Force a clipped step and later exercise the disabled limiter.
				if step == 2 {
					opt.Gamma, oracle.Gamma = 0.25, 0.25
				}
				if step == 5 {
					opt.Gamma, oracle.Gamma = 0, 0
				}
				prev := oracle.st[0].prev
				apolloSerialUpdate(oracle, ref, g, step)
				if step == 2 && oracle.st[0].prev != prev*0.25 {
					t.Fatal("fixture missed clipping")
				}
				if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					t.Fatal(err)
				}
				got, want := opt.st[0], oracle.st[0]
				if math.Float64bits(got.prev) != math.Float64bits(want.prev) {
					t.Fatalf("step %d norm %g want %g", step, got.prev, want.prev)
				}
				assertFlatBitsEqual(t, got.m, want.m, "first moment", m <= n, m, n, tc.r)
				assertFlatBitsEqual(t, got.v, want.v, "second moment", m <= n, m, n, tc.r)
				for i := range m {
					for j := range n {
						if math.Float64bits(p.AtF64(i, j)) != math.Float64bits(ref.AtF64(i, j)) {
							t.Fatalf("step %d [%d,%d] got %g want %g", step, i, j, p.AtF64(i, j), ref.AtF64(i, j))
						}
					}
				}
			}
		})
	}
}

func TestAPOLLOChannelOrder(t *testing.T) {
	const channels, rank = 2049, 129
	values := make([]float64, channels*rank)
	rng := rand.New(rand.NewPCG(1234, 5678))
	for i := range values {
		values[i] = rng.NormFloat64()
	}
	for _, left := range []bool{false, true} {
		got := make([]float64, channels)
		apolloSquares(got, values, left)
		for channel := range channels {
			var want float64
			for k := range rank {
				i := channel*rank + k
				if left {
					i = k*channels + channel
				}
				want += values[i] * values[i]
			}
			if got[channel] != want {
				t.Fatalf("left=%v channel %d got %g want %g", left, channel, got[channel], want)
			}
		}
	}
}

func TestAPOLLOOverlappingContiguousRows(t *testing.T) {
	// Each weight row overlaps the following gradient row. Writing weights
	// as we read gradients must still use the original gradient values.
	const rows, cols = 32, 64
	storage := tensor.New(tensor.F64, tensor.Shape{rows + 1, cols})
	for i := range storage.Storage().F64() {
		storage.Storage().F64()[i] = float64(i%239-119) / 64
	}
	weight, err := storage.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	gradient, err := storage.Slice(0, 0, rows)
	if err != nil {
		t.Fatal(err)
	}
	ref := weight.Cast(tensor.F64)
	snapshot := gradient.Cast(tensor.F64)
	for _, tc := range []struct{ p, g *tensor.Tensor }{{weight, gradient}, {ref, snapshot}} {
		opt := NewAPOLLO([]*tensor.Tensor{tc.p}, 0.01, 42, WithAPOLLORank(5))
		if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return tc.g }); err != nil {
			t.Fatal(err)
		}
	}
	assertFlatBitsEqual(t, flatF64(weight), flatF64(ref), "overlapping update", true, rows, cols, 5)
}

func TestAPOLLOSeparatelyWrappedOverlap(t *testing.T) {
	for _, tc := range []struct {
		name               string
		rows, cols, offset int
	}{
		{"serial", 2, 4, 2},
		{"parallel", 512, 512, 512},
		{"reverse", 512, 512, -512},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.rows * tc.cols
			startW, startG := max(tc.offset, 0), max(-tc.offset, 0)
			data := make([]float32, n+startW+startG)
			for i := range data {
				data[i] = float32(i%239-119) / 64
			}
			shape := tensor.Shape{tc.rows, tc.cols}
			weight := tensor.WrapFloat32(shape, data[startW:startW+n])
			grad := tensor.WrapFloat32(shape, data[startG:startG+n])
			ref, snapshot := weight.Cast(tensor.F32), grad.Cast(tensor.F32)
			for _, pair := range []struct{ p, g *tensor.Tensor }{{weight, grad}, {ref, snapshot}} {
				opt := NewAPOLLO([]*tensor.Tensor{pair.p}, 0.01, 42, WithAPOLLORank(5))
				if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return pair.g }); err != nil {
					t.Fatal(err)
				}
			}
			for i, x := range flatF32(weight) {
				if math.Float32bits(x) != math.Float32bits(flatF32(ref)[i]) {
					t.Fatalf("overlapping update differs at %d: got %g want %g", i, x, flatF32(ref)[i])
				}
			}
		})
	}
}
