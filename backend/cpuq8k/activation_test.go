//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestActivationRounding(t *testing.T) {
	for _, peak := range []float32{-127, 127} {
		x := make([]float32, 512)
		copy(x, []float32{peak, .5, 1.5, 2.5, -1.5, -2.5})
		got, ok := quantize(x)
		if !ok || len(got) != 2 {
			t.Fatal("failed to quantize two blocks")
		}
		sign := 1
		if peak > 0 {
			sign = -1
		}
		want := []int{-127, 0, 2 * sign, 2 * sign, -2 * sign, -2 * sign}
		for i, v := range want {
			if int(got[0].qs[i]) != v {
				t.Fatalf("peak %g, element %d = %d, want %d", peak, i, got[0].qs[i], v)
			}
		}
		if float32(got[0].scale) != float32(sign) || got[0].sums[0] != -127 || got[1].scale != 0 {
			t.Fatal("wrong signed scale, group sum or zero block")
		}
	}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(-1)), math.SmallestNonzeroFloat32} {
		x := make([]float32, 256)
		x[0] = v
		if _, ok := quantize(x); ok {
			t.Fatalf("represented %v as a finite activation block", v)
		}
	}
}

func TestWeightSnapshot(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
	const rows, cols = 12, 768
	for _, tc := range []struct {
		qt    gguf.QuantType
		bytes int
	}{{gguf.Q4_K, 144}, {gguf.Q6_K, 210}} {
		source := make([]byte, rows*(cols/256)*tc.bytes)
		rng := rand.New(rand.NewPCG(19, 31))
		for i := range source {
			source[i] = byte(rng.Uint32())
		}
		// Include a signaling half NaN and a signed zero among the stored scales.
		if tc.qt == gguf.Q4_K {
			copy(source, []byte{1, 0x7c, 0, 0x80})
		} else {
			copy(source[208:], []byte{1, 0x7c})
		}
		want := slices.Clone(source)
		handle, err := (provider{}).UploadQuant(source, uint32(tc.qt), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		clear(source)
		w := handle.(*weight)
		if _, err := w.QMatMul(tensor.New(tensor.F32, tensor.Shape{0, cols})); err != nil {
			t.Fatal(err)
		}
		if len(w.raw) != 0 {
			t.Fatal("eagerly allocated fallback weights")
		}
		w.mu.RLock()
		equal := slices.Equal(w.original(), want)
		w.mu.RUnlock()
		if !equal {
			t.Fatalf("weight snapshot changed for %v", tc.qt)
		}
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
