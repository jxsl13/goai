package nn

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestAdapterVectorBits(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 71))
	finite := func() float32 {
		for {
			bits := rng.Uint32()
			if bits&0x7f800000 != 0x7f800000 {
				return math.Float32frombits(bits)
			}
		}
	}
	for _, n := range []int{1, 63, 64, 65, 79, 128, 16389} {
		base, delta := make([]float32, n), make([]float32, n)
		for i := range base {
			base[i], delta[i] = finite(), finite()
		}
		if n >= 64 {
			base[0], delta[0] = -math.MaxFloat32, math.MaxFloat32
			base[1], delta[1] = math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32
			base[2], delta[2] = math.Float32frombits(1<<31), math.Float32frombits(1<<31)
			base[3] = math.Float32frombits(0x7fc00123)
		}
		for _, alpha := range []float64{1, 2, -0.73, 1.123, math.Pi, math.SmallestNonzeroFloat64, math.MaxFloat64} {
			for _, inplace := range []bool{false, true} {
				dst := make([]float32, n)
				src := base
				if inplace {
					dst = slices.Clone(base)
					src = dst
				}
				done := adapterAddPrefix(dst, src, delta, alpha)
				if n >= 64 && done != n&^7 {
					t.Fatalf("unexpected prefix %d for n=%d", done, n)
				}
				for i := range done {
					want := float32(math.FMA(alpha, float64(delta[i]), float64(base[i])))
					if math.Float32bits(dst[i]) != math.Float32bits(want) {
						t.Fatalf("alpha %g element %d got %08x want %08x", alpha, i, math.Float32bits(dst[i]), math.Float32bits(want))
					}
				}
				for i := done; i < n; i++ {
					var want float32
					if inplace {
						want = base[i]
					}
					if math.Float32bits(dst[i]) != math.Float32bits(want) {
						t.Fatal("tail modified")
					}
				}
			}
			dst := make([]float32, n)
			k := float32(alpha)
			done := adapterScalePrefix(dst, base, k)
			if n >= 64 && done != n&^15 {
				t.Fatal("unexpected scale prefix")
			}
			for i := range done {
				if math.Float32bits(dst[i]) != math.Float32bits(base[i]*k) {
					t.Fatalf("scale %g element %d", k, i)
				}
			}
		}
		if adapterAddPrefix(base, base, delta, math.Inf(1)) != 0 || adapterScalePrefix(base, delta, float32(math.NaN())) != 0 {
			t.Fatal("exceptional scale")
		}
		delta[0] = float32(math.NaN())
		if adapterAddPrefix(base, base, delta, 1) != 0 {
			t.Fatal("nonfinite delta must fall back")
		}
	}
}
