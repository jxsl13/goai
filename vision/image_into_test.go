package vision_test

import (
	"fmt"
	"image"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/vision"
)

func ExampleImageTensorInto() {
	dst := make([]float32, 3*32*48)
	x, err := vision.ImageTensorInto(dst, image.NewGray(image.Rect(0, 0, 48, 32)))
	if err != nil {
		panic(err)
	}
	fmt.Println(x.Shape()[1], x.Shape()[2], x.Shape()[3])
	// Output: 3 32 48
}

func TestImageTensorInto(t *testing.T) {
	for _, kind := range []string{"rgba", "nrgba", "gray", "ycbcr", "other"} {
		for _, w := range []int{1, 15, 16, 17, 31, 32, 33, 513} {
			im := preprocessingImage(kind, w, 65)
			ref := struct{ image.Image }{im}
			if kind == "other" {
				im = ref
			}
			want, err := vision.ImageTensor(ref)
			if err != nil {
				t.Fatal(err)
			}
			n := 3 * w * 65
			buf := make([]float32, n+2)
			for i := range buf {
				buf[i] = float32(math.NaN())
			}
			got, err := vision.ImageTensorInto(buf[1:1], im)
			if err != nil {
				t.Fatal(err)
			}
			data := got.Storage().F32()
			if &data[0] != &buf[1] || cap(data) != n || !got.Shape().Equal(want.Shape()) || !slices.Equal(data, want.Storage().F32()) || !math.IsNaN(float64(buf[0])) || !math.IsNaN(float64(buf[n+1])) {
				t.Fatalf("%s width %d reuse", kind, w)
			}
			buf[0] = 42
			other, err := vision.ImageTensorInto(buf[:n-1:n-1], im)
			if err != nil || buf[0] != 42 || !slices.Equal(other.Storage().F32(), data) {
				t.Fatalf("%s width %d short buffer", kind, w)
			}
		}
	}
	dst := []float32{1, 2, 3}
	for _, bad := range []image.Image{nil, image.NewGray(image.Rectangle{})} {
		if _, err := vision.ImageTensorInto(dst, bad); err == nil || !slices.Equal(dst, []float32{1, 2, 3}) {
			t.Fatal("invalid input")
		}
	}
}

func BenchmarkVisionInto(b *testing.B) {
	for _, size := range []image.Point{image.Pt(224, 224), image.Pt(1280, 720), image.Pt(1920, 1080)} {
		for _, kind := range []string{"rgba", "gray", "nrgba", "ycbcr"} {
			im := preprocessingImage(kind, size.X, size.Y)
			b.Run(fmt.Sprintf("%s/%dx%d/reuse", kind, size.X, size.Y), func(b *testing.B) {
				dst := make([]float32, 3*size.X*size.Y)
				for b.Loop() {
					if _, err := vision.ImageTensorInto(dst, im); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
