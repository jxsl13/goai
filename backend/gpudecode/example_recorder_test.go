package gpudecode_test

import (
	"fmt"

	_ "github.com/jxsl13/goai" // register the backends included in this build
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
)

// A recorded matrix product and its host fallback both calculate the dot product.
func ExampleRecorder() {
	a, b := []float32{2, 3}, []float32{4, 5}
	var factory gpudecode.RecorderFactory
	for _, name := range backend.Available() {
		driver, _ := backend.Get(name)
		if f, ok := driver.(gpudecode.RecorderFactory); ok {
			factory = f
			break
		}
	}
	if factory == nil {
		var sum float32
		for i := range a {
			sum += a[i] * b[i]
		}
		fmt.Println(sum)
		return
	}

	var buffers [3]gpudecode.Buffer
	for i, data := range [][]float32{a, b, {0}} {
		buf, err := factory.NewDecodeBuffer(data)
		if err != nil {
			panic(err)
		}
		defer buf.Release()
		buffers[i] = buf
	}
	rec, err := factory.NewDecodeRecorder()
	if err != nil {
		panic(err)
	}
	defer rec.Free()
	if err := rec.MatMul(buffers[0], buffers[1], buffers[2], 1, len(a), 1); err != nil {
		panic(err)
	}
	if err := rec.Finish(); err != nil {
		panic(err)
	}
	var out [1]float32
	if err := buffers[2].DownloadF32(out[:]); err != nil {
		panic(err)
	}
	fmt.Println(out[0])
	// Output: 23
}
