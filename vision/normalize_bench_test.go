package vision_test

import (
	"encoding/binary"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

var imageMeans = []float64{0.485, 0.456, 0.406}
var imageStds = []float64{0.229, 0.224, 0.225}

func normalizationViews(t testing.TB, dtype tensor.Dtype) map[string]*tensor.Tensor {
	t.Helper()
	x, err := vision.ImageTensor(preprocessingImage("rgba", 1280, 720))
	if err != nil {
		t.Fatal(err)
	}
	x = x.Cast(dtype)
	crop, err := vision.CropImage(x, image.Rect(80, 40, 1200, 680))
	if err != nil {
		t.Fatal(err)
	}
	transposed, err := x.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	return map[string]*tensor.Tensor{"full": x, "crop": crop, "transpose": transposed}
}

func BenchmarkVisionNormalize(b *testing.B) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		inputs := normalizationViews(b, dtype)
		for _, kind := range []string{"full", "crop", "transpose"} {
			b.Run(fmt.Sprintf("%v/%s", dtype, kind), func(b *testing.B) {
				x := inputs[kind]
				for b.Loop() {
					if _, err := vision.NormalizeImage(x, imageMeans, imageStds); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportVisionNormalize(t *testing.T) {
	dir := os.Getenv("GOAI_VISION_COMPARE_DIR")
	if dir == "" {
		t.Skip("set GOAI_VISION_COMPARE_DIR to export")
	}
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for name, x := range normalizationViews(t, dtype) {
			got, err := vision.NormalizeImage(x, imageMeans, imageStds)
			if err != nil {
				t.Fatal(err)
			}
			f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%v-%s.bin", dtype, name)))
			if err != nil {
				t.Fatal(err)
			}
			if dtype == tensor.F32 {
				err = binary.Write(f, binary.LittleEndian, got.Storage().F32())
			} else {
				err = binary.Write(f, binary.LittleEndian, got.Storage().F64())
			}
			if closeErr := f.Close(); closeErr != nil {
				t.Fatal(closeErr)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}
