package vision

import (
	"image"
	"slices"
	"testing"
)

// TestBilinearResizeMatchesPillow pins the filter llama.cpp uses for Gemma 3
// (Pillow's antialiased bilinear, as resize_pillow implements it). Halving
// 0,0,255,255 widens the triangle to two input pixels: output 0 weighs
// inputs 0, 1 and 2 by 3:3:1, so it is 255/7 → 36; output 1 mirrors it.
func TestBilinearResizeMatchesPillow(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 4, 1))
	for x, v := range []uint8{0, 0, 255, 255} {
		copy(img.Pix[4*x:], []uint8{v, v, v, 255})
	}
	got, err := resizeRGB(img, image.Pt(2, 1), bilinearFilter)
	if err != nil {
		t.Fatal(err)
	}
	if want := []uint8{36, 36, 36, 219, 219, 219}; !slices.Equal(got, want) {
		t.Fatalf("bilinear halving = %v, Pillow %v", got, want)
	}
	// Upscaling 0,255 to four pixels interpolates between pixel centers.
	img = image.NewNRGBA(image.Rect(0, 0, 2, 1))
	copy(img.Pix[4:], []uint8{255, 255, 255, 255})
	for i := 3; i < 8; i += 4 {
		img.Pix[i] = 255
	}
	if got, err = resizeRGB(img, image.Pt(4, 1), bilinearFilter); err != nil {
		t.Fatal(err)
	}
	if want := []uint8{0, 0, 0, 64, 64, 64, 191, 191, 191, 255, 255, 255}; !slices.Equal(got, want) {
		t.Fatalf("bilinear doubling = %v, Pillow %v", got, want)
	}
}
