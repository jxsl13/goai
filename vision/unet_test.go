package vision_test

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

// TestUNetMatchesSMP checks vision.UNet against segmentation_models_pytorch.Unet
// on the depth-3 ResNet-18 fixture from scripts/golden_unet.py, in float64.
func TestUNetMatchesSMP(t *testing.T) {
	u, err := vision.OpenUNet("testdata/unet_tiny.safetensors", vision.WithUNetDtype(tensor.F64))
	if err != nil {
		t.Fatal(err)
	}
	if u.Depth() != 3 || u.Classes() != 2 {
		t.Fatalf("depth %d classes %d, want 3 and 2", u.Depth(), u.Classes())
	}
	fix, err := npz.LoadFile("testdata/unet_tiny_torch.npz")
	if err != nil {
		t.Fatal(err)
	}
	got, err := u.Forward(backend.NewContext(), fix["x"])
	if err != nil {
		t.Fatal(err)
	}
	if d := maxRelDiff(t, got, fix["logits"]); d > 1e-10 {
		t.Fatalf("max relative difference %.3g from smp, want ≤ 1e-10", d)
	}
}

func TestUNetRejectsBadInput(t *testing.T) {
	u, err := vision.OpenUNet("testdata/unet_tiny.safetensors", vision.WithUNetDtype(tensor.F32))
	if err != nil {
		t.Fatal(err)
	}
	for _, shape := range []tensor.Shape{{1, 3, 40, 70}, {1, 1, 40, 72}, {3, 40, 72}} {
		if _, err := u.Forward(backend.NewContext(), tensor.New(tensor.F32, shape)); err == nil {
			t.Errorf("Forward accepted %v", shape)
		}
	}
	if _, err := vision.LoadUNet(map[string]*tensor.Tensor{}); err == nil {
		t.Error("LoadUNet accepted an empty state dict")
	}
}

// TestTextMaskUNetMatchesSMP runs the real TareHimself/comic-text-mask checkpoint
// (MIT) when it is present under models/textmask, in float32, against smp's float32
// output on the same normalized image.
func TestTextMaskUNetMatchesSMP(t *testing.T) {
	path := "../models/textmask/comic-text-mask.safetensors"
	if p := os.Getenv("GOAI_TEXTMASK_MODEL"); p != "" {
		path = p
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("text-mask checkpoint not present at %s", path)
	}
	u, err := vision.OpenUNet(path)
	if err != nil {
		t.Fatal(err)
	}
	fix, err := npz.LoadFile("testdata/textmask_torch.npz")
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	got, err := u.Forward(backend.NewContext(), fix["x"])
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("96×128 forward on CPU: %v", time.Since(start))
	want := fix["logits"]
	if d := maxRelDiff(t, got, want); d > 1e-3 {
		t.Fatalf("max relative difference %.3g from smp, want ≤ 1e-3", d)
	}
	gs, ws := got.Contiguous().Storage().F32(), want.Contiguous().Storage().F32()
	flips := 0
	for i := range gs {
		if (gs[i] > 0) != (ws[i] > 0) {
			flips++
		}
	}
	if flips > len(gs)/10000 {
		t.Fatalf("%d of %d mask pixels differ from smp", flips, len(gs))
	}
}

// maxRelDiff is max|got−want| / max(1, max|want|).
func maxRelDiff(t *testing.T, got, want *tensor.Tensor) float64 {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	g, w := got.Cast(tensor.F64).Storage().F64(), want.Cast(tensor.F64).Storage().F64()
	scale, diff := 1.0, 0.0
	for i := range w {
		scale = math.Max(scale, math.Abs(w[i]))
		diff = math.Max(diff, math.Abs(g[i]-w[i]))
	}
	return diff / scale
}
