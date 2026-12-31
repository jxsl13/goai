package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/tensor"
)

func TestWKVForwardBatchBits(t *testing.T) {
	for _, seq := range []int{8, 9, 32, 33, 34, 128, 129, 130, 513} {
		checkWKVForwardBatch[float32](t, seq)
		checkWKVForwardBatch[float64](t, seq)
	}
}

func checkWKVForwardBatch[T float32 | float64](t *testing.T, seq int) {
	const d = 19
	rng := rand.New(rand.NewPCG(381, 33))
	k, v, out := make([]T, seq*d), make([]T, seq*d), make([]T, seq*d)
	for i := range k {
		k[i], v[i] = T(rng.NormFloat64()), T(rng.NormFloat64())
		out[i] = 77
	}
	w, u := tensor.New(tensor.F64, tensor.Shape{d}), tensor.New(tensor.F64, tensor.Shape{d})
	for c := range d {
		w.SetF64([]float64{0, -0.037, 0.017, 1.3, 800}[c%5], c)
		u.SetF64(rng.NormFloat64(), c)
	}
	if !wkvBatch(k, v, w, u, out, seq, d, 1, 16) {
		t.Fatal("finite batch declined")
	}
	for c := range d {
		aa, bb, pp := 0.0, 0.0, -1e38
		for i := range seq {
			j := i*d + c
			if c == 0 || c > 16 {
				if out[j] != 77 {
					t.Fatal("overwrote neighboring channel")
				}
				continue
			}
			key, value := float64(k[j]), float64(v[j])
			score := key + u.AtF64(c)
			peak := fmath.Max(pp, score)
			a, b := math.Exp(pp-peak), math.Exp(score-peak)
			want := T((a*aa + b*value) / (a*bb + b))
			if math.Float64bits(float64(out[j])) != math.Float64bits(float64(want)) {
				t.Fatalf("seq %d at %d got %x want %x", seq, j, out[j], want)
			}
			prev := pp - w.AtF64(c)
			pp = fmath.Max(prev, key)
			a, b = math.Exp(prev-pp), math.Exp(key-pp)
			aa, bb = a*aa+b*value, a*bb+b
		}
	}
	// A late exceptional key is discovered after earlier tiles wrote output.
	// The caller must replay the whole band, including the tail.
	k[(seq-2)*d+2] = T(math.NaN())
	if wkvBatch(k, v, w, u, out, seq, d, 1, 16) {
		t.Fatal("nonfinite batch accepted")
	}
	clear(out)
	wkvChannels(k, v, w, u, out, seq, d)
	if !math.IsNaN(float64(out[(seq-1)*d+2])) || math.IsNaN(float64(out[(seq-1)*d+3])) {
		t.Fatal("exceptional lane did not replay independently")
	}
}
