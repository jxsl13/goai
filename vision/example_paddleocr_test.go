package vision_test

import (
	"fmt"
	"image"

	"github.com/jxsl13/goai/vision"
)

// ExamplePaddleOCRProjector turns an image into embedding rows for a
// PaddleOCR-VL language model. The fixture is a small random-weight mmproj
// GGUF; the real one is PaddleOCR-VL-1.5's mmproj file. Each row covers a
// 28×28-pixel tile of the resized image.
func ExamplePaddleOCRProjector() {
	m, err := vision.OpenPaddleOCRProjector("testdata/paddleocr_tiny.gguf")
	if err != nil {
		panic(err)
	}
	defer m.Close()
	rows, tiles, err := m.Project(nil, image.NewGray(image.Rect(0, 0, 84, 28)))
	if err != nil {
		panic(err)
	}
	fmt.Println("tiles", tiles, "rows", rows.Shape(), "width", m.OutputWidth())
	// Output: tiles (3,1) rows (3, 24) width 24
}
