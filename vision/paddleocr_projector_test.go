package vision

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
)

func paddleOCRRGB(t *testing.T, img *tensor.Tensor) ([]uint8, image.Point) {
	t.Helper()
	s := img.Shape()
	if len(s) != 3 || s[2] != 3 {
		t.Fatalf("image shape %v, want [H, W, 3]", s)
	}
	c := img.Cast(tensor.F64).Contiguous().Storage().F64()
	rgb := make([]uint8, len(c))
	for i, v := range c {
		rgb[i] = uint8(v)
	}
	return rgb, image.Pt(s[1], s[0])
}

// paddleOCRRelDiff is the largest absolute difference relative to the
// reference's largest magnitude.
func paddleOCRRelDiff(t *testing.T, got, want *tensor.Tensor) float64 {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("shape %v, want %v", got.Shape(), want.Shape())
	}
	g := got.Cast(tensor.F64).Contiguous().Storage().F64()
	w := want.Cast(tensor.F64).Contiguous().Storage().F64()
	var diff, scale float64
	for i := range w {
		diff = max(diff, math.Abs(g[i]-w[i]))
		scale = max(scale, math.Abs(w[i]))
	}
	return diff / scale
}

// TestPaddleOCRProjectorMatchesTransformers runs a random-weight PaddleOCR
// mmproj GGUF against transformers' PaddleOCR-VL vision model and projector in
// float64, with the original position interpolation. The three image shapes
// shrink and stretch the 5×5 position table along each axis.
func TestPaddleOCRProjectorMatchesTransformers(t *testing.T) {
	m, err := OpenPaddleOCRProjector("testdata/paddleocr_tiny.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	fix, err := npz.LoadFile("testdata/paddleocr_tiny_ref.npz")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a", "b", "c"} {
		rgb, size := paddleOCRRGB(t, fix[name+"_rgb"])
		got, grid, err := m.projectRGB(backend.NewContext(), rgb, size)
		if err != nil {
			t.Fatal(err)
		}
		if grid != image.Pt(size.X/28, size.Y/28) {
			t.Fatalf("%s: tile grid %v for a %v image", name, grid, size)
		}
		if d := paddleOCRRelDiff(t, got, fix[name+"_out"]); d > 1e-5 {
			t.Errorf("%s: relative difference %.3g from transformers, want ≤ 1e-5", name, d)
		}
		img := image.NewNRGBA(image.Rect(0, 0, size.X, size.Y))
		for i := range size.X * size.Y {
			copy(img.Pix[4*i:], rgb[3*i:3*i+3])
			img.Pix[4*i+3] = 255
		}
		public, _, err := m.Project(nil, img)
		if err != nil {
			t.Fatal(err)
		}
		if d := paddleOCRRelDiff(t, public, got); d != 0 {
			t.Errorf("%s: Project differs from the tower on an image that needs no resize (%.3g)", name, d)
		}
	}
}

// TestPaddleOCRImageSize replays the original smart_resize on sizes around
// each rule's boundaries.
func TestPaddleOCRImageSize(t *testing.T) {
	b, err := os.ReadFile("testdata/paddleocr_sizes.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct {
		MinPixels int     `json:"min_pixels"`
		MaxPixels int     `json:"max_pixels"`
		Factor    int     `json:"factor"`
		Cases     [][]int `json:"cases_width_height_to_width_height"`
	}
	if err := json.Unmarshal(b, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Cases) < 100 {
		t.Fatalf("only %d size cases", len(golden.Cases))
	}
	for _, c := range golden.Cases {
		got, err := paddleOCRImageSize(image.Pt(c[0], c[1]), golden.Factor, golden.MinPixels, golden.MaxPixels)
		want := image.Pt(c[2], c[3])
		if want == (image.Point{}) {
			if err == nil {
				t.Errorf("%dx%d: got %v, want an aspect-ratio error", c[0], c[1], got)
			}
			continue
		}
		if err != nil || got != want {
			t.Errorf("%dx%d: got %v (%v), want %v", c[0], c[1], got, err, want)
		}
	}
}

// TestPaddleOCRRealProjector compares the real PaddleOCR-VL-1.5 projector
// with transformers in float32 on a rendered line of text. Set
// GOAI_PADDLEOCR_MMPROJ to the mmproj GGUF to run it.
func TestPaddleOCRRealProjector(t *testing.T) {
	path := os.Getenv("GOAI_PADDLEOCR_MMPROJ")
	if path == "" {
		t.Skip("set GOAI_PADDLEOCR_MMPROJ to a PaddleOCR-VL-1.5 mmproj GGUF")
	}
	m, err := OpenPaddleOCRProjector(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	fix, err := npz.LoadFile("testdata/paddleocr_vision_real.npz")
	if err != nil {
		t.Fatal(err)
	}
	rgb, size := paddleOCRRGB(t, fix["rgb"])
	got, _, err := m.projectRGB(backend.NewContext(), rgb, size)
	if err != nil {
		t.Fatal(err)
	}
	d := paddleOCRRelDiff(t, got, fix["out"])
	t.Logf("relative difference from transformers: %.3g", d)
	if d > 2e-3 {
		t.Fatalf("relative difference %.3g, want ≤ 2e-3", d)
	}
}
