package nn_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestAMPStorageViews(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, storage := range []tensor.Dtype{dt, tensor.F32} {
			t.Run(dt.String()+"/"+storage.String(), func(t *testing.T) {
				const n = 1<<18 + 37
				base := tensor.Full(storage, tensor.Shape{n + 2}, -5)
				w, err := base.Slice(0, 1, n+1)
				if err != nil {
					t.Fatal(err)
				}
				mp := nn.NewMixedPrecision([]*tensor.Tensor{w}, dt)
				master := mp.Masters[0]
				src := master.Storage().F32()
				for i := range src {
					src[i] = float32(i%251-125) / 257
				}
				copy(src, []float32{0, math.Float32frombits(1 << 31), 0x1p-24, 0x1p-25, 65504, 65520, math.Float32frombits(0xff800123), math.Float32frombits(0x7ffc0000)})
				mp.Sync()
				want := tensor.New(dt, w.Shape())
				for i, v := range src {
					want.SetF64(float64(v), i)
				}
				if storage == dt {
					if !slices.Equal(base.Storage().U16()[1:n+1], want.Storage().U16()) {
						t.Fatal("half bits differ from scalar conversion")
					}
				} else {
					for i, v := range base.Storage().F32()[1 : n+1] {
						if math.Float32bits(v) != math.Float32bits(float32(want.AtF64(i))) {
							t.Fatalf("simulated value differs at %d", i)
						}
					}
				}
				if base.AtF64(0) != -5 || base.AtF64(n+1) != -5 {
					t.Fatal("sync wrote outside the compute view")
				}
			})
		}
	}
}

func TestAMPStorageGradients(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			const n = 1<<18 + 37
			base := tensor.Full(dt, tensor.Shape{n + 2}, -5)
			g, err := base.Slice(0, 1, n+1)
			if err != nil {
				t.Fatal(err)
			}
			for i := range n {
				g.SetF64(float64(i%251-125)/257, i)
			}
			g.SetF64(math.Copysign(0, -1), 0)
			g.SetF64(0x1p-24, 1)
			w := tensor.New(dt, g.Shape())
			mp := nn.NewMixedPrecision([]*tensor.Tensor{w}, dt)
			grad := func(*tensor.Tensor) *tensor.Tensor { return g }
			want := slices.Clone(base.Storage().U16())
			var sum float64
			for i := range n {
				v := g.AtF64(i)
				sum += v * v
			}
			clipped, norm := nn.ClipGradNorm(mp.Compute, grad, 0.75)
			if norm != math.Sqrt(sum) {
				t.Fatalf("norm %.17g want %.17g", norm, math.Sqrt(sum))
			}
			ref := tensor.New(dt, g.Shape())
			for i := range n {
				ref.SetF64(g.AtF64(i)*(0.75/norm), i)
			}
			if !slices.Equal(clipped(w).Storage().U16(), ref.Storage().U16()) {
				t.Fatal("clipped values differ from scalar path")
			}
			var found bool
			u := mp.UnscaleGrads(grad, 7, &found)
			out := u(mp.Masters[0])
			if found {
				t.Fatal("unexpected overflow")
			}
			for i, v := range out.Storage().F32() {
				if math.Float32bits(v) != math.Float32bits(float32(g.AtF64(i)*(1.0/7))) {
					t.Fatalf("unscale differs at %d", i)
				}
			}
			if !slices.Equal(want, base.Storage().U16()) {
				t.Fatal("gradient mutated")
			}
			for _, i := range []int{15, n - 1} {
				for _, v := range []float64{math.Inf(-1), math.NaN()} {
					found = false
					g.SetF64(v, i)
					got := u(mp.Masters[0]).AtF64(i)
					if !found || !(got == v || math.IsNaN(got) && math.IsNaN(v)) {
						t.Fatalf("missed %v at %d", v, i)
					}
					g.SetF64(1, i)
					u(mp.Masters[0])
					if !found {
						t.Fatal("clean gradient cleared a previous overflow")
					}
				}
			}
		})
	}
}
