package vision_test

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

// ExampleRTDETR_Detect finds objects in an image and prints their boxes in
// source pixels. The fixture is a small random-weight RT-DETR-v2 with 3 classes
// and 20 queries; the real ogkalu/comic-text-and-bubble-detector checkpoint
// needs no options and reports bubble, text_bubble and text_free.
func ExampleRTDETR_Detect() {
	m, err := vision.OpenRTDETR("testdata/rtdetr_tiny.safetensors",
		vision.WithRTDETREncoderHeads(4), vision.WithRTDETRQueries(20), vision.WithRTDETRInputSize(128, 96))
	if err != nil {
		panic(err)
	}
	img := image.NewRGBA(image.Rect(0, 0, 256, 192))
	draw.Draw(img, img.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	dets, err := m.Detect(backend.NewContext(), img, 0)
	if err != nil {
		panic(err)
	}
	fmt.Println(len(dets), "candidates for", m.Classes(), "classes")
	d := dets[0]
	fmt.Printf("best: class %d, box width %.0f px of 256\n", d.Class, d.Box[2]-d.Box[0])
	// Output:
	// 60 candidates for 3 classes
	// best: class 2, box width 38 px of 256
}

// ExampleRTDETROption runs the detector in float64 for a comparison with a
// float64 reference, on a 128×96 input (H and W must be multiples of 32).
func ExampleRTDETROption() {
	m, err := vision.OpenRTDETR("testdata/rtdetr_tiny.safetensors", vision.WithRTDETRDtype(tensor.F64),
		vision.WithRTDETREncoderHeads(4), vision.WithRTDETRQueries(20))
	if err != nil {
		panic(err)
	}
	logits, boxes, err := m.Forward(backend.NewContext(), tensor.New(tensor.F64, tensor.Shape{1, 3, 96, 128}))
	if err != nil {
		panic(err)
	}
	fmt.Println(logits.Dtype(), logits.Shape(), boxes.Shape())
	// Output: f64 (1, 20, 3) (1, 20, 4)
}

// ExampleDetection crops a detected region; Box is (x0, y0, x1, y1) in the
// source image's pixels.
func ExampleDetection() {
	d := vision.Detection{Class: 1, Score: 0.95, Box: [4]float64{88.7, 64.6, 252.6, 121.1}}
	r := image.Rect(int(d.Box[0]), int(d.Box[1]), int(d.Box[2]+0.5), int(d.Box[3]+0.5))
	fmt.Println(r, r.Dx(), "x", r.Dy())
	// Output: (88,64)-(253,121) 165 x 57
}
