//go:build arm64

package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/half"
)

func TestDotIQ1SBlockNeonKnownValue(t *testing.T) {
	x := [qkK]float32{}
	raw := [iq1sBlockSize]byte{}
	for i := range x {
		x[i] = 1
	}
	binary.LittleEndian.PutUint16(raw[:], f32ToF16(1))
	got := dotIQ1SRowNeon(&x[0], &raw[0], half.F16TableBase(), &iq1sDeltaGrid[0][0][0], &iq1sOddScales[0], 1)
	const want = -224
	if got != want {
		t.Fatalf("dotIQ1SBlockNeon = %v (%#016x), want %d", got, math.Float64bits(got), want)
	}
}

func TestDotIQ1SAsmRandomRaw(t *testing.T) {
	rng := rand.New(rand.NewSource(20260822))
	maxRel := 0.0
	for trial := range 100 {
		k := []int{256, 512, 4096}[trial%3]
		x := make([]float32, k)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * math.Pow(2, float64(rng.Intn(9)-4)))
		}
		raw := make([]byte, k/qkK*iq1sBlockSize)
		if _, err := rng.Read(raw); err != nil {
			t.Fatal(err)
		}
		for b := 0; b*qkK < k; b++ {
			scale := [...]float32{0.03125, -0.0625, 0.125, 0.5, 2}[(trial+b)%5]
			//perfscan:ignore PS4001 randomized gate writes one f16 scale per strided IQ1_S super-block
			binary.LittleEndian.PutUint16(raw[b*iq1sBlockSize:], f32ToF16(scale))
		}
		xBefore, rawBefore := slices.Clone(x), slices.Clone(raw)
		got, want := dotIQ1SRowASM(x, raw, k), dotIQ1SRow(x, raw, k)
		rel := math.Abs(got-want) / (math.Abs(want) + 1e-9)
		maxRel = max(maxRel, rel)
		if rel > 1e-4 {
			t.Fatalf("trial=%d k=%d: asm %v vs scalar %v (relative=%g)", trial, k, got, want, rel)
		}
		if !slices.Equal(x, xBefore) || !bytes.Equal(raw, rawBefore) {
			t.Fatalf("trial=%d k=%d: kernel mutated an input", trial, k)
		}
	}
	if maxRel > 1e-4 {
		t.Fatalf("maximum scalar-relative error %g exceeds 1e-4", maxRel)
	}
	t.Logf("maximum scalar-relative error across arbitrary raw rows: %g", maxRel)
}

func TestDotIQ1SAsmCancellationHeavy(t *testing.T) {
	const k = 4096
	raw := makeIQ1SRaw(k)
	copy(raw[len(raw)/2:], raw[:len(raw)/2])
	x := make([]float32, k)
	for i := range k / 2 {
		v := float32(math.Sin(float64(i)*0.13) * 64)
		x[i], x[k/2+i] = v, -v
	}
	x[k-1] += 0.25
	got, want := dotIQ1SRowASM(x, raw, k), dotIQ1SRow(x, raw, k)
	rel := math.Abs(got-want) / (math.Abs(want) + 1e-9)
	if rel > 1e-4 {
		t.Fatalf("cancellation-heavy asm %v vs scalar %v (relative=%g)", got, want, rel)
	}
}

func TestDotIQ1SAsmAllocs(t *testing.T) {
	const k = 4096
	x, raw := benchF32(k), makeIQ1SRaw(k)
	if got := testing.AllocsPerRun(1000, func() {
		iq1SDotSink = dotIQ1SRowASM(x, raw, k)
	}); got != 0 {
		t.Fatalf("dotIQ1SRowASM allocations = %g, want 0", got)
	}
}

var iq1SDotSink float64

func BenchmarkDotIQ1SPaths(b *testing.B) {
	const k = 4096
	x, raw := benchF32(k), makeIQ1SRaw(k)
	paths := []struct {
		name string
		dot  func([]float32, []byte, int) float64
	}{{"scalar", dotIQ1SRow}, {"neon", dotIQ1SRowASM}}
	if os.Getenv("GOAI_GGUF_IQ1S_NEON_FIRST") != "" {
		paths[0], paths[1] = paths[1], paths[0]
	}
	for _, path := range paths {
		b.Run(path.name, func(b *testing.B) {
			b.SetBytes(k * 4)
			b.ReportAllocs()
			for b.Loop() {
				iq1SDotSink = path.dot(x, raw, k)
			}
		})
	}
}

func BenchmarkQMatMulIQ1SPaths(b *testing.B) {
	paths := []struct {
		name string
		dot  func([]float32, []byte, int) float64
	}{{"scalar", dotIQ1SRow}, {"neon", dotIQ1SRowASM}}
	if os.Getenv("GOAI_GGUF_IQ1S_NEON_FIRST") != "" {
		paths[0], paths[1] = paths[1], paths[0]
	}
	old := dotIQ1SRowFn
	defer func() { dotIQ1SRowFn = old }()
	for _, shape := range []struct {
		name string
		n    int
	}{{"N64_K1024", 64}, {"N4096_K1024", 4096}} {
		b.Run(shape.name, func(b *testing.B) {
			for _, path := range paths {
				b.Run(path.name, func(b *testing.B) {
					dotIQ1SRowFn = path.dot
					benchQMatMulIQ1SNK(b, 1, shape.n, 1024)
				})
			}
		})
	}
}
