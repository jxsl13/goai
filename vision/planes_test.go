package vision_test

import (
	"image"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func TestImageUnitEveryByte(t *testing.T) {
	for _, width := range []int{15, 16, 17, 31, 32, 33, 257} {
		bounds := image.Rect(-2, 3, width-2, 260)
		gray, rgba := image.NewGray(bounds), image.NewRGBA(bounds)
		nrgba := image.NewNRGBA(bounds)
		for i := range gray.Pix {
			gray.Pix[i] = byte(i)
			rgba.Pix[4*i], rgba.Pix[4*i+1], rgba.Pix[4*i+2], rgba.Pix[4*i+3] = byte(i), byte(i*7), byte(255-i), 255
			copy(nrgba.Pix[4*i:4*i+3], rgba.Pix[4*i:])
			// At width 257 every byte and alpha pair occurs in a vector lane.
			nrgba.Pix[4*i+3] = byte(i / width)
		}
		for _, im := range []image.Image{gray, rgba, nrgba} {
			got, err := vision.ImageTensor(im)
			if err != nil {
				t.Fatal(err)
			}
			for i := range gray.Pix {
				r, g, b, _ := im.At(bounds.Min.X+i%width, bounds.Min.Y+i/width).RGBA()
				for c, v := range []uint32{r, g, b} {
					if got.Storage().F32()[c*len(gray.Pix)+i] != float32(v>>8)/255 {
						t.Fatalf("%T width=%d channel=%d sample=%d", im, width, c, v>>8)
					}
				}
			}
		}
	}
}

func TestNormalizeImageStrides(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		x := tensor.New(dtype, tensor.Shape{3, 3, 69, 137})
		for i := range x.Numel() {
			v := math.Sin(float64(i)) * 100
			if dtype == tensor.F32 {
				x.Storage().F32()[i] = float32(v)
			} else {
				x.Storage().F64()[i] = v
			}
		}
		batch, err := x.Slice(0, 1, 3)
		if err != nil {
			t.Fatal(err)
		}
		for _, size := range []image.Point{image.Pt(1, 1), image.Pt(7, 4), image.Pt(15, 9), image.Pt(16, 16), image.Pt(129, 64), image.Pt(130, 65)} {
			crop, err := vision.CropImage(batch, image.Rectangle{Min: image.Pt(3, 2), Max: size.Add(image.Pt(3, 2))})
			if err != nil {
				t.Fatal(err)
			}
			tr, err := crop.Transpose(2, 3)
			if err != nil {
				t.Fatal(err)
			}
			swapped, err := tr.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for _, in := range []*tensor.Tensor{batch, crop, tr, swapped} {
				s := in.Shape()
				got, err := vision.NormalizeImage(in, imageMeans[:s[1]], imageStds[:s[1]])
				if err != nil {
					t.Fatal(err)
				}
				if got.Storage() == in.Storage() || !got.IsContiguous() || !got.Shape().Equal(s) {
					t.Fatal("expected fresh dense output")
				}
				for n := range s[0] {
					for c := range s[1] {
						for y := range s[2] {
							for z := range s[3] {
								v := in.AtF64(n, c, y, z)
								want := (v - imageMeans[c]) / imageStds[c]
								if dtype == tensor.F32 {
									want = float64((float32(v) - float32(imageMeans[c])) / float32(imageStds[c]))
								}
								if got.AtF64(n, c, y, z) != want {
									t.Fatalf("%v %v %v at %d,%d,%d,%d", dtype, s, in.Strides(), n, c, y, z)
								}
							}
						}
					}
				}
			}
		}
	}
}
