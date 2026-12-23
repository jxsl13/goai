package vision_test

import (
	"image"
	"image/png"
	"math"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/npz"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func openTinyRTDETR(t *testing.T, opts ...vision.RTDETROption) *vision.RTDETR {
	t.Helper()
	opts = append([]vision.RTDETROption{vision.WithRTDETRDtype(tensor.F64), vision.WithRTDETREncoderHeads(4), vision.WithRTDETRQueries(20)}, opts...)
	m, err := vision.OpenRTDETR("testdata/rtdetr_tiny.safetensors", opts...)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestRTDETRMatchesTransformers checks vision.RTDETR against transformers'
// RTDetrV2ForObjectDetection on the random-weight fixture from
// scripts/golden_rtdetr.py, in float64: ResNet-vd backbone, hybrid encoder,
// top-k query selection and two decoder layers with deformable attention.
func TestRTDETRMatchesTransformers(t *testing.T) {
	m := openTinyRTDETR(t)
	if m.Classes() != 3 {
		t.Fatalf("classes %d, want 3", m.Classes())
	}
	fix, err := npz.LoadFile("testdata/rtdetr_tiny_ref.npz")
	if err != nil {
		t.Fatal(err)
	}
	logits, boxes, err := m.Forward(backend.NewContext(), fix["pixels"])
	if err != nil {
		t.Fatal(err)
	}
	if d := maxRelDiff(t, logits, fix["logits"]); d > 1e-9 {
		t.Errorf("logits: max relative difference %.3g from transformers, want ≤ 1e-9", d)
	}
	if d := maxRelDiff(t, boxes, fix["boxes"]); d > 1e-9 {
		t.Errorf("boxes: max relative difference %.3g from transformers, want ≤ 1e-9", d)
	}
}

// TestRTDETRSensitivity shows the parity test constrains the deformable
// sampling: a different offset scale moves the boxes far past the tolerance.
func TestRTDETRSensitivity(t *testing.T) {
	m := openTinyRTDETR(t, vision.WithRTDETROffsetScale(0.25))
	fix, err := npz.LoadFile("testdata/rtdetr_tiny_ref.npz")
	if err != nil {
		t.Fatal(err)
	}
	_, boxes, err := m.Forward(backend.NewContext(), fix["pixels"])
	if err != nil {
		t.Fatal(err)
	}
	if d := maxRelDiff(t, boxes, fix["boxes"]); d < 1e-3 {
		t.Fatalf("offset scale 0.25 changed the boxes by only %.3g", d)
	}
}

func TestRTDETRRejectsBadInput(t *testing.T) {
	m := openTinyRTDETR(t)
	for _, x := range []*tensor.Tensor{
		tensor.New(tensor.F64, tensor.Shape{1, 3, 96, 100}),
		tensor.New(tensor.F64, tensor.Shape{1, 1, 96, 128}),
		tensor.New(tensor.F32, tensor.Shape{1, 3, 96, 128}),
	} {
		if _, _, err := m.Forward(backend.NewContext(), x); err == nil {
			t.Errorf("Forward accepted %v %v", x.Dtype(), x.Shape())
		}
	}
	if _, err := vision.LoadRTDETR(map[string]*tensor.Tensor{}); err == nil {
		t.Error("LoadRTDETR accepted an empty state dict")
	}
}

// TestComicDetectorMatchesTransformers runs the real
// ogkalu/comic-text-and-bubble-detector checkpoint (Apache-2.0) when it is
// present under models/detector, in float32, against transformers' float64
// output on a rendered 640×640 page.
func TestComicDetectorMatchesTransformers(t *testing.T) {
	path := "../models/detector/model.safetensors"
	if p := os.Getenv("GOAI_RTDETR_MODEL"); p != "" {
		path = p
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("detector checkpoint not present at %s", path)
	}
	m, err := vision.OpenRTDETR(path)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open("testdata/rtdetr_page.png")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	fix, err := npz.LoadFile("testdata/rtdetr_page_ref.npz")
	if err != nil {
		t.Fatal(err)
	}
	dets, err := m.Detect(backend.NewContext(), img, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// Reference detections above 0.5, from the float64 logits and boxes.
	logits, boxes := fix["logits"], fix["boxes"]
	var want []vision.Detection
	q, c := logits.Shape()[1], logits.Shape()[2]
	for i := range q * c {
		s := sigmoidRef(logits.AtF64(0, i/c, i%c))
		if s > 0.5 {
			b := [4]float64{}
			for j := range 4 {
				b[j] = boxes.AtF64(0, i/c, j)
			}
			want = append(want, vision.Detection{Class: i % c, Score: s, Box: [4]float64{
				(b[0] - b[2]/2) * 640, (b[1] - b[3]/2) * 640, (b[0] + b[2]/2) * 640, (b[1] + b[3]/2) * 640}})
		}
	}
	if len(want) != 7 {
		t.Fatalf("fixture has %d detections above 0.5, want the 7 from scripts/golden_rtdetr.py", len(want))
	}
	if len(dets) != len(want) {
		t.Fatalf("got %d detections, transformers %d: %+v", len(dets), len(want), dets)
	}
	for _, w := range want {
		found := false
		for _, d := range dets {
			if d.Class == w.Class && abs(d.Score-w.Score) < 2e-3 && boxDist(d.Box, w.Box) < 0.5 {
				found = true
			}
		}
		if !found {
			t.Errorf("no detection matches transformers' %+v; got %+v", w, dets)
		}
	}
}

func boxDist(a, b [4]float64) float64 {
	var d float64
	for i := range a {
		d = max(d, abs(a[i]-b[i]))
	}
	return d
}

func abs(x float64) float64 { return math.Abs(x) }

func sigmoidRef(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func TestRTDETRDetectLimitsQueryClassPairs(t *testing.T) {
	size := image.Pt(128, 96)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			m := openTinyRTDETR(t, vision.WithRTDETRDtype(dtype), vision.WithRTDETRInputSize(size.X, size.Y))
			dets, err := m.Detect(backend.NewContext(), image.NewRGBA(image.Rectangle{Max: size}), 0)
			if err != nil {
				t.Fatal(err)
			}
			if len(dets) != 20 {
				t.Fatalf("got %d query/class pairs, want the top 20", len(dets))
			}
			for i := 1; i < len(dets); i++ {
				if dets[i-1].Score < dets[i].Score {
					t.Fatalf("detection %d scored above its predecessor", i)
				}
			}
		})
	}
}
