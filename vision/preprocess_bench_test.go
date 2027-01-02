package vision_test

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/vision"
)

func preprocessingImage(kind string, w, h int) image.Image {
	rect := image.Rect(0, 0, w, h)
	rng := rand.New(rand.NewPCG(81, 472))
	fill := func(p []byte) {
		for i := range p {
			p[i] = byte(rng.Uint32())
		}
	}
	switch kind {
	case "rgba":
		im := image.NewRGBA(rect)
		fill(im.Pix)
		for i := 3; i < len(im.Pix); i += 4 {
			im.Pix[i] = 255
		}
		return im
	case "gray":
		im := image.NewGray(rect)
		fill(im.Pix)
		return im
	case "nrgba":
		im := image.NewNRGBA(rect)
		fill(im.Pix)
		return im
	default:
		im := image.NewYCbCr(rect, image.YCbCrSubsampleRatio420)
		fill(im.Y)
		fill(im.Cb)
		fill(im.Cr)
		return im
	}
}

func BenchmarkVisionPreprocess(b *testing.B) {
	for _, size := range []image.Point{image.Pt(224, 224), image.Pt(1280, 720), image.Pt(1920, 1080)} {
		for _, kind := range []string{"rgba", "gray", "nrgba", "ycbcr"} {
			im := preprocessingImage(kind, size.X, size.Y)
			name := fmt.Sprintf("%s/%dx%d", kind, size.X, size.Y)
			b.Run(name+"/tensor", func(b *testing.B) {
				for b.Loop() {
					if _, err := vision.ImageTensor(im); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(name+"/resize", func(b *testing.B) {
				for b.Loop() {
					if _, err := vision.ResizeRGB(im, image.Pt(224, 224)); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportVisionPreprocess(t *testing.T) {
	dir := os.Getenv("GOAI_VISION_COMPARE_DIR")
	if dir == "" {
		t.Skip("set GOAI_VISION_COMPARE_DIR to export")
	}
	write := func(name string, p []byte) {
		if err := os.WriteFile(filepath.Join(dir, name), p, 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, kind := range []string{"rgba", "gray", "nrgba", "ycbcr"} {
		im := preprocessingImage(kind, 1280, 720)
		switch m := im.(type) {
		case *image.RGBA:
			write(kind+".raw", m.Pix)
		case *image.NRGBA:
			write(kind+".raw", m.Pix)
		case *image.Gray:
			write(kind+".raw", m.Pix)
		case *image.YCbCr:
			write(kind+".raw", append(append(slices.Clone(m.Y), m.Cb...), m.Cr...))
		}
		pix, err := vision.ResizeRGB(im, image.Pt(224, 224))
		if err != nil {
			t.Fatal(err)
		}
		write(kind+".rgb", pix)
		x, err := vision.ImageTensor(im)
		if err != nil {
			t.Fatal(err)
		}
		data := x.Storage().F32()
		out := make([]byte, len(data)*4)
		for i, v := range data {
			binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(v))
		}
		write(kind+".f32", out)
	}
}
