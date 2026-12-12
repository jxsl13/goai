//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func quantize(x []float32) (activationRow, bool) {
	var r activationRow
	ok := r.quantize(x)
	return r, ok
}

func activationSum(q activationRow, block, group int) int16 {
	sum := int16(q[block].sums[group])
	if runtime.GOARCH == "arm64" {
		sum += int16(q[block].sums[group+8]) << 8
	}
	return sum
}

func TestActivationRounding(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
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
		if float32(got[0].scale) != float32(sign) || activationSum(got, 0, 0) != -127 || got[1].scale != 0 {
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
		if tc.qt == gguf.Q6_K {
			bytes := w.tileBytes / (cols / 256)
			t.Logf("prepared Q6_K tile uses %d bytes", bytes)
			if expected := os.Getenv("GOAI_TEST_Q6_TILE_BYTES"); expected != "" && strconv.Itoa(bytes) != expected {
				t.Fatalf("Q6_K tile uses %d bytes, want %s", bytes, expected)
			}
		}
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

// Compare every quantized byte, subgroup sum and scale against the scalar
// signed-peak, ties-to-even definition independently of any weight kernel.
func TestVectorActivationMatchesReference(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
	rng := rand.New(rand.NewPCG(3137, 1949))
	x := make([]float32, 4*256)
	for trial := range 160 {
		shift := (trial*41)%241 - 120
		for i := range x {
			x[i] = float32(math.Ldexp(2*rng.Float64()-1, shift))
		}
		if trial%5 == 0 {
			for b := range 4 {
				peak := float32(math.Ldexp(1, shift))
				if trial%2 == 0 {
					peak = -peak
				}
				x[b*256+trial%61] = peak
				x[b*256+255-trial%61] = -peak
			}
		}
		q, ok := quantize(x)
		if !ok {
			t.Fatalf("rejected finite case %d", trial)
		}
		for b := range q {
			row := x[b*256:][:256]
			var peak float32
			for _, v := range row {
				if math.Abs(float64(v)) > math.Abs(float64(peak)) {
					peak = v
				}
			}
			multiplier := float32(-127) / peak
			if math.Float32bits(float32(q[b].scale)) != math.Float32bits(1/multiplier) {
				t.Fatalf("trial %d block %d scale", trial, b)
			}
			var sums [8]int16
			for i, v := range row {
				want := int8(min(127, math.RoundToEven(float64(v*multiplier))))
				if int8(q[b].qs[i]) != want {
					t.Fatalf("trial %d block %d value %d", trial, b, i)
				}
				sums[i/32] += int16(want)
			}
			for i, v := range sums {
				if activationSum(q, b, i) != v {
					t.Fatalf("trial %d block %d sum %d", trial, b, i)
				}
			}
		}
	}
	for i := range 256 {
		row := make([]float32, 256)
		row[0] = 1
		row[i] = math.Float32frombits(0x7fc15000 + uint32(i))
		if _, ok := quantize(row); ok {
			t.Fatalf("accepted NaN at %d", i)
		}
	}
}

func TestReuseActivationRow(t *testing.T) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		t.Skip("requires vector kernel")
	}
	var reused activationRow
	for _, blocks := range []int{8, 1, 0, 3, 32, 4, 17} {
		x := make([]float32, blocks*256)
		for i := range x {
			x[i] = float32((i+blocks)%127-63) / 8
		}
		if blocks > 0 {
			x[len(x)-1] = float32(math.NaN())
			if reused.quantize(x) {
				t.Fatal("accepted a nonfinite last block")
			}
			clear(x[len(x)-256:])
		}
		want, ok := quantize(x)
		if !ok || !reused.quantize(x) || !slices.Equal(want, reused) {
			t.Fatalf("reused scratch differs for %d blocks", blocks)
		}
	}
}
