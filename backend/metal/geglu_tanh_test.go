//go:build darwin && cgo

package metal_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
)

func TestMetalGeGLUTanhSaturation(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	gate := []float32{-100, -13.1796875, -4, -1, 0, 0.5, 1, 4, 13.1796875, 100}
	up := []float32{2, -3, 0.25, 4, -4, 2, -0.5, 1, 3, 2}
	x, y := profileBuffer(t, gate), profileBuffer(t, up)
	r, err := (metal.Backend{}).NewDecodeRecorderPool()(true)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if err := r.Binary(x, y, x, gpudecode.BinaryGeGLUTanh); err != nil {
		t.Fatal(err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, len(gate))
	if err := x.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	for i, v := range gate {
		f := float64(v)
		want := 0.5 * f * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(f+0.044715*f*f*f))) * float64(up[i])
		if !(math.Abs(float64(got[i])-want) <= 2e-6*max(1, math.Abs(want))) {
			t.Fatalf("GeGLU(%g, %g) = %g, want %g", v, up[i], got[i], want)
		}
	}
}
