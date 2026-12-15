package opfixture

import (
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
)

// CheckResize2D compares native F32 resize with the PyTorch fixture and
// checks strided input, singleton axes and nearest-neighbor bit copies.
func CheckResize2D(t *testing.T, be backend.Backend) {
	t.Helper()
	if _, ok := be.Kernel(backend.OpUpsample2D, tensor.F32); !ok {
		t.Fatalf("%s has no native F32 resize kernel", be.Name())
	}
	_, file, _, _ := runtime.Caller(0)
	fix, err := npz.LoadFile(filepath.Join(filepath.Dir(file), "..", "..", "nn", "testdata", "upsample_pool_torch.npz"))
	if err != nil {
		t.Fatal(err)
	}
	ctx := backend.NewContext().WithBackend(be)
	x := fix["x"].Cast(tensor.F32)
	for _, mode := range []struct {
		name  string
		value backend.UpsampleMode
	}{{"nearest", backend.UpsampleNearest}, {"bilinear", backend.UpsampleBilinear}} {
		for _, size := range [][2]int{{10, 14}, {7, 9}, {3, 4}, {5, 7}} {
			key := fmt.Sprintf("up_%s_%dx%d", mode.name, size[0], size[1])
			t.Run(key, func(t *testing.T) {
				a := backend.UpsampleAttrs{Mode: mode.value, OutH: size[0], OutW: size[1]}
				out, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{x}, a)
				if err != nil {
					t.Fatal(err)
				}
				want := fix[key].Cast(tensor.F32)
				tol := float64(0)
				if mode.value == backend.UpsampleBilinear {
					tol = 5e-7
				}
				checkResizeValues(t, out[0], want, tol)
			})
		}
	}

	base := tensor.WrapFloat32(tensor.Shape{1, 1, 4, 1}, []float32{
		math.Float32frombits(0x80000000), float32(math.Inf(1)),
		float32(math.Inf(-1)), math.Float32frombits(0x7fc12345),
	})
	view, err := base.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	a := backend.UpsampleAttrs{OutH: 3, OutW: 8}
	out, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{view}, a)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range out[0].Storage().F32() {
		want := base.Storage().F32()[(i%8)/2]
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("nearest changed source bits at %d: %08x vs %08x", i, math.Float32bits(got), math.Float32bits(want))
		}
	}

	view, err = x.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	a = backend.UpsampleAttrs{OutH: 1, OutW: 11, Mode: backend.UpsampleBilinear}
	got, err := backend.Execute(ctx, backend.OpUpsample2D, []*tensor.Tensor{view}, a)
	if err != nil {
		t.Fatal(err)
	}
	want, err := backend.Execute(backend.NewContext().WithBackend(backend.Reference()), backend.OpUpsample2D, []*tensor.Tensor{view}, a)
	if err != nil {
		t.Fatal(err)
	}
	checkResizeValues(t, got[0], want[0], 5e-7)
}

func checkResizeValues(t *testing.T, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	for i, x := range got.Storage().F32() {
		y := want.Storage().F32()[i]
		if diff := math.Abs(float64(x) - float64(y)); !(diff <= tol*max(1, math.Abs(float64(y)))) {
			t.Fatalf("element %d = %g, want %g (tolerance %g)", i, x, y, tol)
		}
	}
}
