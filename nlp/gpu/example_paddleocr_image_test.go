package gpu_test

import (
	"image"
	_ "image/png"
	"os"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/vision"
)

func ExampleGeneratePaddleOCRImage() {
	raw, err := gguf.OpenRawModel("PaddleOCR-VL-1.5.gguf")
	if err != nil {
		panic(err)
	}
	defer raw.Close()
	decoder, err := gpu.NewMetalFromGGUF(raw, 2048)
	if err != nil {
		panic(err)
	}
	defer decoder.Release()
	projector, err := vision.OpenPaddleOCRProjector("PaddleOCR-VL-1.5-mmproj.gguf")
	if err != nil {
		panic(err)
	}
	defer projector.Close()
	file, err := os.Open("page-crop.png")
	if err != nil {
		panic(err)
	}
	defer file.Close()
	img, _, err := image.Decode(file)
	if err != nil {
		panic(err)
	}
	rows, grid, err := projector.Project(nil, img)
	if err != nil {
		panic(err)
	}
	tokenizer, err := nlp.SPMFromGGUF(raw.Metadata)
	if err != nil {
		panic(err)
	}
	prefix := tokenizer.EncodeSpecial("<|begin_of_sentence|>User: <|IMAGE_START|>")
	suffix := tokenizer.EncodeSpecial("<|IMAGE_END|>OCR:\nAssistant:\n")
	eos := tokenizer.EncodeSpecial("</s>")
	ids, err := gpu.GeneratePaddleOCRImage(decoder, prefix, suffix, rows, grid, 128, nlp.WithEOS(eos...))
	if err != nil {
		panic(err)
	}
	if len(ids) > 0 && len(eos) == 1 && ids[len(ids)-1] == eos[0] {
		ids = ids[:len(ids)-1]
	}
	text := tokenizer.Decode(ids)
	_ = text
}
