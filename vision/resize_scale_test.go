package vision_test

import (
	"bytes"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/vision"
)

var scaleCases = []struct {
	name string
	w, h int
}{
	{"up", 128, 96},
	{"near", 256, 256},
	{"twice", 448, 448},
	{"third", 672, 672},
	{"hd", 1280, 720},
	{"full", 1920, 1080},
	{"ultra", 3840, 2160},
}

var scaleFormats = []string{"nrgba", "rgba", "gray", "ycbcr"}

func BenchmarkResizeScale(b *testing.B) {
	for _, tc := range scaleCases {
		for _, kind := range scaleFormats {
			src := preprocessingImage(kind, tc.w, tc.h)
			b.Run(fmt.Sprintf("%s/%s", tc.name, kind), func(b *testing.B) {
				for b.Loop() {
					if _, err := vision.ResizeRGB(src, image.Pt(224, 224)); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// Export preconverted YCbCr for the Pillow control, which therefore
// gets to skip the cost of the color conversion required of GoAI.
func TestExportResizeScale(t *testing.T) {
	dir := os.Getenv("GOAI_SCALE_DIR")
	if dir == "" {
		t.Skip("set GOAI_SCALE_DIR to export resize results")
	}
	var r vision.RGBResizer
	work := make([]byte, 224*224*3)
	for _, tc := range scaleCases {
		for _, kind := range scaleFormats {
			src := preprocessingImage(kind, tc.w, tc.h)
			dst, err := vision.ResizeRGB(src, image.Pt(224, 224))
			if err != nil {
				t.Fatal(err)
			}
			for range 2 {
				for i, v := range dst {
					work[i] = ^v
				}
				got, err := r.ResizeInto(work[:0], src, image.Pt(224, 224))
				if err != nil || !bytes.Equal(got, dst) || &got[0] != &work[0] {
					t.Fatalf("%s/%s workspace mismatch: %v", tc.name, kind, err)
				}
			}
			stem := filepath.Join(dir, fmt.Sprintf("%s-%s-%d-%d", tc.name, kind, tc.w, tc.h))
			if err := os.WriteFile(stem+".rgb", dst, 0600); err != nil {
				t.Fatal(err)
			}
			if os.Getenv("GOAI_SCALE_INPUTS") == "" {
				continue
			}
			var raw []byte
			switch im := src.(type) {
			case *image.NRGBA:
				raw = im.Pix
			case *image.RGBA:
				raw = im.Pix
			case *image.Gray:
				raw = im.Pix
			case *image.YCbCr:
				raw, err = vision.ResizeRGB(im, im.Bounds().Size())
				if err != nil {
					t.Fatal(err)
				}
			}
			if err := os.WriteFile(stem+".raw", raw, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}
}
