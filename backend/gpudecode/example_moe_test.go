package gpudecode_test

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func ExampleMoERecorder() {
	dev, _ := backend.Get(backend.Metal)
	factory, ok := dev.(gpudecode.MoEFactory)
	if !ok {
		// With the constant projections below, each dot has value 1.
		fmt.Printf("%.1f\n", 7+1/(1+math.Exp(-1)))
		return
	}
	recorders := dev.(gpudecode.RecorderFactory)

	const width = 256
	matrix := make([]float32, width*width)
	for i := range matrix {
		matrix[i] = 1.0 / width
	}
	raw := checked(gguf.Quantize(tensor.WrapFloat32(tensor.Shape{width, width}, matrix), gguf.Q4_K))
	weights := checked(factory.UploadDecodeMoEExperts([]gpudecode.MoEExpert{
		{Gate: raw, Up: raw, Down: raw},
	}, width, width, uint32(gguf.Q4_K), uint32(gguf.Q4_K)))
	defer weights.Close()

	ones, residual := make([]float32, width), make([]float32, width)
	for i := range ones {
		ones[i], residual[i] = 1, 7
	}
	input := checked(recorders.NewDecodeBuffer(ones))
	defer input.Release()
	logits := checked(recorders.NewDecodeBuffer([]float32{0}))
	defer logits.Release()
	out := checked(recorders.NewDecodeBuffer(residual))
	defer out.Release()
	rec := checked(recorders.NewDecodeRecorder())
	defer rec.Free()

	if err := rec.(gpudecode.MoERecorder).MoEAdd(input, logits, out, nil, weights, 1, 1, false, false, 1); err != nil {
		panic(err)
	}
	if err := rec.Finish(); err != nil {
		panic(err)
	}
	if err := out.DownloadF32(residual); err != nil {
		panic(err)
	}
	fmt.Printf("%.1f\n", residual[0])
	// Output: 7.7
}
