package vision_test

import (
	"crypto/sha256"
	"fmt"
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func TestResizeRGBMatchesPillow(t *testing.T) {
	// Pillow 13.0.0 bicubic hashes, generated from the straight RGB bytes below.
	expected := []struct {
		size image.Point
		hash string
	}{
		{image.Pt(5, 4), "086fdeea14c92c3ec03e635abc68f50c973b8c9e3fa9ffcc7b282a733dccdbb8"},
		{image.Pt(5, 7), "444152a88c20ce02ff863caf99fd07592f912d0b5e6d3ca67ec0d3c4f8fab202"},
		{image.Pt(8, 4), "65f265b309cd9b3b7533e90693d9f55759f442df8bc6456497f5ac4009714c07"},
		{image.Pt(3, 2), "788dbcf4bda7da04e67bec6155177b669447af65ba2808235509364a0c7d1bd0"},
		{image.Pt(7, 6), "41cfc5b1f60b966161918e8ce550e705acdf209cc2a5032e4511bf2bd7f81090"},
	}
	parent := image.NewNRGBA(image.Rect(-5, 17, 6, 26))
	rect := image.Rect(-2, 19, 3, 23)
	src := parent.SubImage(rect).(*image.NRGBA)
	for i := range 20 {
		src.SetNRGBA(rect.Min.X+i%5, rect.Min.Y+i/5, color.NRGBA{R: byte(i*31 + 19), G: byte(i*11 + 83), B: byte(i*53 + 7), A: byte(i * 13)})
	}
	// Both the standard-library fast path and the generic image.Image path
	// must read the same subimage without applying its alpha channel.
	wrapped := struct{ image.Image }{src}
	for _, tc := range expected {
		for _, im := range []image.Image{src, wrapped} {
			got, err := vision.ResizeRGB(im, tc.size)
			if err != nil {
				t.Fatal(err)
			}
			if hash := fmt.Sprintf("%x", sha256.Sum256(got)); hash != tc.hash {
				t.Errorf("%T %v hash %s, want %s", im, tc.size, hash, tc.hash)
			}
		}
	}
	if _, err := vision.ResizeRGB(src, image.Pt(0, 7)); err == nil {
		t.Error("accepted a zero width")
	}
}

func TestImageTensorPreprocessing(t *testing.T) {
	src := image.NewNRGBA(image.Rect(5, -3, 8, -1))
	src.SetNRGBA(6, -2, color.NRGBA{R: 240, G: 160, B: 80, A: 128})
	x, err := vision.ImageTensor(src)
	if err != nil {
		t.Fatal(err)
	}
	if !x.Shape().Equal(tensor.Shape{1, 3, 2, 3}) {
		t.Fatal(x.Shape())
	}
	r, g, b, _ := src.At(6, -2).RGBA()
	for c, v := range []uint32{r, g, b} {
		if got, want := float32(x.AtF64(0, c, 1, 1)), float32(v>>8)/255; got != want {
			t.Fatalf("channel %d got %g, want %g", c, got, want)
		}
	}
	ctx := backend.NewContext()
	pad := backend.ReflectPad2DAttrs{Left: 1, Right: 1, Top: 1, Bottom: 1}
	padded, err := vision.ReflectPadImage(ctx, x, pad)
	if err != nil {
		t.Fatal(err)
	}
	if padded.AtF64(0, 0, 0, 0) != x.AtF64(0, 0, 1, 1) {
		t.Fatal("reflect padding repeated an edge")
	}
	crop, err := vision.CropImage(padded, image.Rect(1, 1, 4, 3))
	if err != nil {
		t.Fatal(err)
	}
	if crop.Storage() != padded.Storage() {
		t.Fatal("crop copied storage")
	}
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		stats, err := vision.NormalizeImage(crop.Cast(dtype), []float64{.25, .25, .25}, []float64{.5, .5, .5})
		if err != nil {
			t.Fatal(err)
		}
		if got, want := stats.AtF64(0, 0, 1, 1), (x.AtF64(0, 0, 1, 1)-.25)/.5; math.Abs(got-want) > 1e-7 {
			t.Fatalf("%v normalization %g, want %g", dtype, got, want)
		}
	}
	out, err := vision.ResizeImage(ctx, crop, image.Pt(6, 4), backend.UpsampleNearest)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := out.AtF64(0, 0, 2, 2), x.AtF64(0, 0, 1, 1); got != want {
		t.Fatalf("resized pixel %g, want %g", got, want)
	}
	if _, err := vision.CropImage(x, image.Rect(0, 0, 4, 2)); err == nil {
		t.Error("accepted out-of-bounds crop")
	}
	if _, err := vision.NormalizeImage(x, []float64{0, 0, 0}, []float64{1, 0, 1}); err == nil {
		t.Error("accepted zero standard deviation")
	}
	if _, err := vision.FitImageSize(image.Pt(100, 50), 16, 0, 100); err == nil {
		t.Error("accepted budget smaller than a tile")
	}
}

func ExampleFitImageSize() {
	size, err := vision.FitImageSize(image.Pt(641, 479), 32, 0, 500000)
	if err != nil {
		panic(err)
	}
	fmt.Println(size)
	// Output: (640,480)
}
