package vision_test

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"testing"

	"github.com/jxsl13/goai/vision"
)

func ExampleRGBResizer_ResizeInto() {
	var resizer vision.RGBResizer
	var rgb []byte
	for _, w := range []int{32, 32, 64} {
		img := image.NewGray(image.Rect(0, 0, w, 32))
		var err error
		rgb, err = resizer.ResizeInto(rgb, img, image.Pt(16, 16))
		if err != nil {
			panic(err)
		}
		fmt.Println(len(rgb))
	}
	// Output:
	// 768
	// 768
	// 768
}

func TestRGBResizerReuse(t *testing.T) {
	var r vision.RGBResizer
	buf := make([]byte, 3*224*224+2)
	for _, src := range []image.Point{image.Pt(721, 481), image.Pt(63, 49), image.Pt(1, 1), image.Pt(721, 481)} {
		for _, dst := range []image.Point{image.Pt(224, 224), image.Pt(5, 13), image.Pt(8, src.Y), image.Pt(src.X, 8), src} {
			for _, kind := range []string{"nrgba", "rgba", "ycbcr", "gray", "other", "rgba"} {
				im := preprocessingImage(kind, src.X, src.Y)
				if kind == "other" {
					im = struct{ image.Image }{im}
				}
				if rgba, ok := im.(*image.RGBA); ok {
					rgba.SetRGBA(0, 0, color.RGBA{R: 32, G: 5, A: 63})
				}
				want, err := vision.ResizeRGB(im, dst)
				if err != nil {
					t.Fatal(err)
				}
				n := len(want)
				if n+2 > len(buf) {
					buf = make([]byte, n+2)
				}
				buf[0], buf[n+1] = 13, 17
				for i := range want {
					buf[1+i] = ^want[i]
				}
				got, err := r.ResizeInto(buf[1:1], im, dst)
				if err != nil || !bytes.Equal(got, want) || &got[0] != &buf[1] || buf[0] != 13 || buf[n+1] != 17 {
					t.Fatalf("%v to %v %s mismatch: %v", src, dst, kind, err)
				}
			}
		}
	}
}

func TestRGBResizerCapacity(t *testing.T) {
	var r vision.RGBResizer
	dst := []byte{1, 2, 3}
	im := image.NewGray(image.Rect(0, 0, 2, 2))
	for _, bad := range []image.Image{nil, image.NewRGBA(image.Rectangle{})} {
		if _, err := r.ResizeInto(dst, bad, image.Pt(1, 1)); err == nil {
			t.Fatal("accepted invalid image")
		}
	}
	if _, err := r.ResizeInto(dst, im, image.Pt(-1, 1)); err == nil {
		t.Fatal("accepted invalid size")
	}
	got, err := r.ResizeInto(dst, im, image.Pt(2, 2))
	if err != nil || len(got) != 12 || !bytes.Equal(dst, []byte{1, 2, 3}) {
		t.Fatal("short destination changed")
	}
	im.Pix[0] = 255
	next, err := r.ResizeInto(nil, im, image.Pt(2, 2))
	if err != nil || next[0] != 255 || got[0] != 0 {
		t.Fatal("stale pixels or retained destination")
	}
}

func BenchmarkResizeWorkspace(b *testing.B) {
	for _, tc := range scaleCases {
		for _, kind := range scaleFormats {
			src := preprocessingImage(kind, tc.w, tc.h)
			size := image.Pt(224, 224)
			b.Run(tc.name+"/"+kind+"/first", func(b *testing.B) {
				for b.Loop() {
					var r vision.RGBResizer
					if _, err := r.ResizeInto(nil, src, size); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(tc.name+"/"+kind+"/reuse", func(b *testing.B) {
				var r vision.RGBResizer
				dst, err := r.ResizeInto(nil, src, size)
				if err != nil {
					b.Fatal(err)
				}
				for b.Loop() {
					if _, err := r.ResizeInto(dst, src, size); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
