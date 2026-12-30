package vision_test

import (
	"image"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/vision"
)

func checkImagePlanes(t *testing.T, im image.Image) {
	t.Helper()
	// Hide the concrete type to force the original image.Image reference path.
	ref := struct{ image.Image }{im}
	got, err := vision.ImageTensor(im)
	if err != nil {
		t.Fatal(err)
	}
	want, err := vision.ImageTensor(ref)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
		t.Fatalf("%T %v tensor mismatch", im, im.Bounds())
	}
	size := im.Bounds().Size()
	for _, dst := range []image.Point{size, image.Pt(13, size.Y), image.Pt(size.X, 18), image.Pt(7, 11), image.Pt(size.X+3, size.Y+3)} {
		a, err := vision.ResizeRGB(im, dst)
		if err != nil {
			t.Fatal(err)
		}
		b, err := vision.ResizeRGB(ref, dst)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, b) {
			t.Fatalf("%T %v resize to %v differs", im, im.Bounds(), dst)
		}
	}
}

func TestImageStandardRows(t *testing.T) {
	parent := image.Rect(-16, -13, 252, 252)
	rect := image.Rect(-7, -5, 249, 251)
	rgba := image.NewRGBA(parent).SubImage(rect).(*image.RGBA)
	nrgba := image.NewNRGBA(parent).SubImage(rect).(*image.NRGBA)
	gray := image.NewGray(parent).SubImage(rect).(*image.Gray)
	for a := range 256 {
		for v := range 256 {
			p := a*rgba.Stride + v*4
			nrgba.Pix[p], nrgba.Pix[p+1], nrgba.Pix[p+2], nrgba.Pix[p+3] = byte(v), byte(255-v), byte(v^a), byte(a)
			rgba.Pix[p], rgba.Pix[p+1], rgba.Pix[p+2], rgba.Pix[p+3] = byte(min(a, v)), byte(min(a, 255-v)), byte(v&a), byte(a)
			gray.Pix[a*gray.Stride+v] = byte(a ^ v)
		}
	}
	checkImagePlanes(t, rgba)
	checkImagePlanes(t, nrgba)
	checkImagePlanes(t, gray)
	for i := 3; i < len(rgba.Pix); i += 4 {
		rgba.Pix[i] = 255
	}
	checkImagePlanes(t, rgba)
}

func TestImageChromaRows(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 567))
	for _, ratio := range []image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio440, image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420, image.YCbCrSubsampleRatio411, image.YCbCrSubsampleRatio410} {
		src := image.NewYCbCr(image.Rect(-20, -20, 96, 96), ratio)
		for _, plane := range [][]byte{src.Y, src.Cb, src.Cr} {
			for i := range plane {
				plane[i] = byte(rng.Uint32())
			}
		}
		for _, x := range []int{-7, 3, 4} {
			checkImagePlanes(t, src.SubImage(image.Rect(x, 5, 85, 79)))
		}
	}
}
