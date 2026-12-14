// Package opfixture checks backend kernels against the PyTorch fixtures the
// scripts/golden_*.py generators write, so every backend runs the same check.
package opfixture

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
)

// GridSampleCases are the cases of ops/testdata/grid_sample_torch.npz.
var GridSampleCases = []string{"random", "aligned", "row"}

// CheckGridSample runs backend.OpGridSample on be for every fixture case and
// both align_corners settings in dtype, and fails t when an output differs
// from torch by more than tol. It returns the outputs by case name so callers
// can compare backends with each other.
func CheckGridSample(t testing.TB, be backend.Backend, dtype tensor.Dtype, tol float64) map[string]*tensor.Tensor {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	fix, err := npz.LoadFile(filepath.Join(filepath.Dir(file), "..", "..", "ops", "testdata", "grid_sample_torch.npz"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := backend.NewContext().WithBackend(be)
	outs := map[string]*tensor.Tensor{}
	for _, name := range GridSampleCases {
		for _, ac := range []bool{false, true} {
			key := fmt.Sprintf("y_%s_ac%d", name, map[bool]int{false: 0, true: 1}[ac])
			x, grid, want := fix["x_"+name], fix["grid_"+name], fix[key]
			if x == nil || grid == nil || want == nil {
				t.Fatalf("fixture misses case %s", key)
			}
			got, err := backend.Execute(ctx, backend.OpGridSample, []*tensor.Tensor{x.Cast(dtype), grid.Cast(dtype)},
				backend.GridSampleAttrs{AlignCorners: ac})
			if err != nil {
				t.Fatalf("%s %s: %v", be.Name(), key, err)
			}
			y := got[0].Contiguous().Cast(tensor.F64)
			if !y.Shape().Equal(want.Shape()) {
				t.Fatalf("%s %s: shape %v, want %v", be.Name(), key, y.Shape(), want.Shape())
			}
			g, w := y.Storage().F64()[y.Offset():], want.Contiguous().Storage().F64()
			for i := range w {
				if d := math.Abs(g[i] - w[i]); !(d <= tol) {
					t.Fatalf("%s %s %v: element %d = %v, torch %v (|diff| %.3g > %.3g)", be.Name(), key, dtype, i, g[i], w[i], d, tol)
				}
			}
			outs[key] = got[0].Contiguous()
		}
	}
	return outs
}
