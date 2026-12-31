package autograd

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestWKVBatchFactorBits(t *testing.T) {
	rng := rand.New(rand.NewPCG(362, 75))
	for _, seq := range []int{8, 9, 127, 128, 129, 513, 1024, 1025, 2048, 2049} {
		for _, decay := range []float64{-2.7, 0, 0.017, 0.41, 3, 801} {
			scratch := getWKVScratch(seq, 1)
			k, v, g := scratch.kcol, scratch.vcol, scratch.gcol
			for i := range seq {
				k[i] = rng.NormFloat64()
				v[i] = rng.NormFloat64()
				g[i] = rng.NormFloat64()
				if i%7 == 0 {
					g[i] = 0
				}
			}
			k[3], k[4] = 0, math.Copysign(0, -1)
			bonus := rng.NormFloat64()
			wantK, wantV := slices.Clone(k), slices.Clone(v)
			wantW, wantU := wkvChannelBackward(seq, wantK, wantV, g, decay, bonus, scratch, false)
			if !wkvFactors(k, decay, bonus, scratch) {
				t.Fatal("finite factors rejected")
			}
			gotW, gotU := wkvChannelBackward(seq, k, v, g, decay, bonus, scratch, true)
			check := func(name string, i int, got, want float64) {
				t.Helper()
				if math.Float64bits(got) != math.Float64bits(want) {
					t.Fatalf("seq=%d decay=%g %s[%d]=%x want %x", seq, decay, name, i, got, want)
				}
			}
			check("decay", 0, gotW, wantW)
			check("bonus", 0, gotU, wantU)
			for i := range seq {
				check("key", i, k[i], wantK[i])
				check("value", i, v[i], wantV[i])
			}
			wkvScratchPool.Put(scratch)
		}
	}
}

func TestWKVFactorFallback(t *testing.T) {
	s := getWKVScratch(257, 1)
	defer wkvScratchPool.Put(s)
	clear(s.kcol)
	if wkvFactors(s.kcol[:7], 1, 2, s) {
		t.Fatal("short scan accepted")
	}
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		for _, i := range []int{0, 1, 128, 256} {
			s.kcol[i] = v
			if wkvFactors(s.kcol, 0.1, 2, s) {
				t.Fatalf("accepted %g at %d", v, i)
			}
			s.kcol[i] = 0
		}
	}
}

// Compare grouped training with independent serial channel scans. The
// last group is deliberately partial and gradients overwrite private inputs.
func TestWKVGroupedBackward(t *testing.T) {
	const seq, d = 257, 131
	k, v, g := make([]float32, seq*d), make([]float64, seq*d), make([]float32, seq*d)
	dk, dv := make([]float32, len(k)), make([]float64, len(v))
	w, u := tensor.New(tensor.F64, tensor.Shape{d}), tensor.New(tensor.F32, tensor.Shape{d})
	dw, du := tensor.New(tensor.F64, tensor.Shape{d}), tensor.New(tensor.F32, tensor.Shape{d})
	rng := rand.New(rand.NewPCG(13, 259))
	for j := range k {
		k[j], v[j], g[j] = float32(rng.NormFloat64()), rng.NormFloat64(), float32(rng.NormFloat64())
	}
	for j := range d {
		w.SetF64(rng.Float64(), j)
		u.SetF64(rng.NormFloat64(), j)
	}
	wkvTypedBackward(k, g, dk, v, dv, w, u, dw, du, seq, d)
	sc := getWKVScratch(seq, 1)
	defer wkvScratchPool.Put(sc)
	for c := range d {
		for i := range seq {
			j := i*d + c
			sc.kcol[i], sc.vcol[i], sc.gcol[i] = float64(k[j]), v[j], float64(g[j])
		}
		a, b := wkvChannelBackward(seq, sc.kcol, sc.vcol, sc.gcol, w.AtF64(c), u.AtF64(c), sc, false)
		if math.Float64bits(a) != math.Float64bits(dw.AtF64(c)) || math.Float32bits(float32(b)) != math.Float32bits(du.Storage().F32()[c]) {
			t.Fatalf("parameter gradient mismatch at %d", c)
		}
		for i := range seq {
			j := i*d + c
			if math.Float32bits(dk[j]) != math.Float32bits(float32(sc.kcol[i])) || math.Float64bits(dv[j]) != math.Float64bits(sc.vcol[i]) {
				t.Fatalf("activation gradient mismatch at %d,%d", i, c)
			}
		}
	}
}
