package ops_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/internal/opfixture"
	"github.com/jxsl13/goai/tensor"
)

// TestGridSampleTorchParity checks OpGridSample against PyTorch's grid_sample
// (scripts/golden_grid_sample.py) on the reference and CPU backends, in float64
// and float32. The two backends must agree bit for bit.
func TestGridSampleTorchParity(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("cpu backend not registered")
	}
	for _, dt := range []struct {
		dtype tensor.Dtype
		tol   float64
	}{{tensor.F64, 1e-12}, {tensor.F32, 1e-5}} {
		opfixture.CheckGridSamplePadding(t, backend.Reference(), dt.dtype)
		opfixture.CheckGridSamplePadding(t, cpu, dt.dtype)
		ref := opfixture.CheckGridSample(t, backend.Reference(), dt.dtype, dt.tol)
		got := opfixture.CheckGridSample(t, cpu, dt.dtype, dt.tol)
		for key, r := range ref {
			a, b := got[key].Cast(tensor.F64).Storage().F64(), r.Cast(tensor.F64).Storage().F64()
			for i := range a {
				if math.Float64bits(a[i]) != math.Float64bits(b[i]) {
					t.Fatalf("%s %v: cpu and ref differ at %d: %v vs %v", key, dt.dtype, i, a[i], b[i])
				}
			}
		}
	}
}
