//go:build darwin && cgo

package metal_test

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestResidualRMSNormMatchesSplit(t *testing.T) {
	requireMetalProfile(t)
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires Apple M2")
	}
	for _, rows := range []int{1, 4, 17} {
		t.Run(strconv.Itoa(rows), func(t *testing.T) { checkResidualRMSNorm(t, rows) })
	}
}

func checkResidualRMSNorm(t *testing.T, rows int) {
	t.Helper()
	const dim = 2048
	const eps = 1e-5
	size := rows * dim
	x, y, g := make([]float32, size), make([]float32, size), make([]float32, dim)
	for i := range x {
		x[i] = float32((i%73)-36) / 31
		y[i] = float32((i%109)-54) / 47
	}
	for i := range g {
		g[i] = 0.75 + float32(i%19)/40
	}
	control := profileBuffer(t, x)
	residual := profileBuffer(t, x)
	update, gain := profileBuffer(t, y), profileBuffer(t, g)
	want, got := profileBuffer(t, make([]float32, size)), profileBuffer(t, make([]float32, size))

	ordinary, err := metal.NewRecorder()
	if err != nil {
		t.Fatal(err)
	}
	defer ordinary.Free()
	if err := ordinary.BinaryN(control, update, control, 0, size); err != nil {
		t.Fatal(err)
	}
	if err := ordinary.RMSNorm(control, gain, want, rows, dim, eps); err != nil {
		t.Fatal(err)
	}
	if err := ordinary.Finish(); err != nil {
		t.Fatal(err)
	}

	r, err := metal.NewProfilingRecorder(4)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Free()
	if used, err := r.ResidualRMSNorm(residual, update, gain, got, rows, dim, eps); !used || err != nil {
		t.Fatalf("residual RMSNorm dispatch used=%v err=%v", used, err)
	}
	if err := r.Finish(); err != nil {
		t.Fatal(err)
	}
	trace, err := r.Profile()
	if err != nil {
		t.Fatal(err)
	}
	if len(trace.Events) != 1 || trace.Events[0].Label != "rmsnorm.residual" {
		t.Fatalf("expected a single residual RMSNorm dispatch, got %v", trace.Events)
	}

	left, right := make([]float32, size), make([]float32, size)
	if err := control.DownloadF32(left); err != nil {
		t.Fatal(err)
	}
	if err := residual.DownloadF32(right); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(left, right) {
		t.Fatal("fused residual differs from split add")
	}
	if err := want.DownloadF32(left); err != nil {
		t.Fatal(err)
	}
	if err := got.DownloadF32(right); err != nil {
		t.Fatal(err)
	}
	for i, v := range left {
		if !(math.Abs(float64(right[i]-v)) <= 2e-6) {
			t.Fatalf("fused norm differs at %d: got %g, want %g", i, right[i], v)
		}
	}
}

func TestRMSNormQ8Projection(t *testing.T) {
	if !metal.Available() || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires Apple M2 Pro")
	}
	t.Run("4096x64", func(t *testing.T) { testutil.CheckRMSNormProjection(t, metal.Backend{}, 4096, 64) })
	t.Run("5120x96", func(t *testing.T) { testutil.CheckRMSNormProjection(t, metal.Backend{}, 5120, 96) })
}

func TestRMSNormF32MatVec(t *testing.T) {
	requireMetalProfile(t)
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		t.Skip("requires the Apple M2 narrow matvec")
	}
	for _, k := range []int{2048, 2560} {
		testutil.CheckRMSNormMatVec(t, metal.Backend{}, k)
	}
}
