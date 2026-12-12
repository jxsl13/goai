//go:build !goexperiment.simd

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestSwiGLUBatchMatchesScalar(t *testing.T) {
	fuser := &Backend{}
	shape := tensor.Shape{512, 1412}
	random := rand.New(rand.NewPCG(8711, 20261212))
	g, u := make([]float32, shape.Numel()), make([]float32, shape.Numel())
	for i := range g {
		switch i % 3 {
		case 0:
			g[i] = float32(random.NormFloat64())
		case 1:
			g[i] = float32(random.Float64()*1200 - 600)
		case 2:
			g[i] = math.Float32frombits(random.Uint32())
			if !(g[i] >= -600 && g[i] <= 600) {
				g[i] = 0
			}
		}
		u[i] = math.Float32frombits(random.Uint32())
	}
	// The first partition must fall back while the other partitions use NEON.
	copy(g, []float32{601, -601, float32(math.Inf(1)), float32(math.Inf(-1)), math.Float32frombits(0x7fa00041)})
	up := tensor.FromFloat32(shape, u)
	want, got := tensor.FromFloat32(shape, g), tensor.FromFloat32(shape, g)
	fuseSwiGLUF32(want.Storage().F32(), up.Storage().F32())
	if !fuser.FuseSwiGLUInPlace(got, up) {
		t.Fatal("SwiGLU rejected contiguous batched projections")
	}
	for i, v := range got.Storage().F32() {
		if actual, expected := math.Float32bits(v), math.Float32bits(want.Storage().F32()[i]); actual != expected {
			t.Fatalf("element %d = %08x, want %08x", i, actual, expected)
		}
		if math.Float32bits(up.Storage().F32()[i]) != math.Float32bits(u[i]) {
			t.Fatalf("up element %d was mutated", i)
		}
	}
	if fuser.FuseSwiGLUInPlace(got, got) {
		t.Fatal("SwiGLU accepted aliased projections")
	}
}

func TestSwiGLUFourLanesValidatesBeforeWriting(t *testing.T) {
	gate := [8]float32{0, -600, 600, 2, 1, -3, 5, 601}
	up := [8]float32{2, 2, 2, 2, 2, 2, 2, 2}
	original := gate
	if fuseSwiGLUFourLanes(&gate[0], &up[0], len(gate)) || gate != original {
		t.Fatal("the native fuser modified a range it rejected")
	}
	gate[7] = 600
	if !fuseSwiGLUFourLanes(&gate[0], &up[0], len(gate)) {
		t.Fatal("the native fuser rejected an in-range input")
	}
}
