package gguf_test

import (
	"bytes"
	"fmt"
	"sort"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// --- Level 1: trivial ---------------------------------------------------------

// ReadFile parses a .gguf file into its version, metadata and tensors. Metadata
// values are typed (here a string architecture and a uint32), keyed by the dotted
// names GGUF uses.
func ExampleReadFile() {
	f, err := gguf.ReadFile("testdata/sample.gguf")
	if err != nil {
		panic(err)
	}
	fmt.Println(f.Metadata["general.architecture"], f.Metadata["goai.test_u32"])
	// Output: goai-test 7
}

// Decode selected embedding rows directly into a reusable float32 buffer.
func ExampleQuantTensor_GatherRowsF32() {
	f, err := gguf.OpenRawModel("testdata/sample.gguf")
	if err != nil {
		panic(err)
	}
	defer f.Close()
	table := f.Tensors["dense_f32"]
	rows := []int{1, 0}
	dst := make([]float32, len(rows)*table.Shape[1])
	if err := table.GatherRowsF32(dst, rows); err != nil {
		panic(err)
	}
	fmt.Println(dst[2], dst[3])
	// Output: 4.75 1.5
}

// --- Level 2: realistic use case ----------------------------------------------

// Tensors come back keyed by name and indexable straight away. A plain f32 weight
// keeps its shape and values exactly, ready to feed into a layer.
func Example() {
	f, _ := gguf.ReadFile("testdata/sample.gguf")

	dense := f.Tensors["dense_f32"] // a [2,3] weight
	fmt.Println(dense.Shape(), dense.AtF64(0, 0), dense.AtF64(1, 2))
	// Output: (2, 3) 1.5 4.75
}

// Quantized weights are transparently dequantized on read: the Q8_0 tensor "q8" is
// stored in 4-bit-scaled blocks in the file but arrives as an ordinary F32 tensor,
// so callers never handle the packed representation.
func ExampleFile_quantizedDequant() {
	f, _ := gguf.ReadFile("testdata/sample.gguf")

	q8 := f.Tensors["q8"]
	fmt.Println(q8.Dtype(), q8.Shape())
	// Output: f32 (64)
}

// --- Level 3: embedded — inspecting a checkpoint ------------------------------

// A common first step with an unfamiliar model is to list what it contains. Here
// every tensor is printed with its shape (names sorted for stable output); the
// sample holds a plain f32 matrix, an f16 vector, and two block-quantized vectors
// (Q4_0 and Q8_0) — all surfaced uniformly as dequantized F32.
func Example_inspectTensors() {
	f, _ := gguf.ReadFile("testdata/sample.gguf")

	names := make([]string, 0, len(f.Tensors))
	for n := range f.Tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		fmt.Printf("%s %v\n", n, f.Tensors[n].Shape())
	}
	// Output:
	// dense_f32 (2, 3)
	// half_f16 (8)
	// q4 (64)
	// q8 (64)
}

func ExampleRawFileHandle_MappedTensorPages() {
	model, err := gguf.OpenRawModel("testdata/sample.gguf")
	if err != nil {
		panic(err)
	}
	defer model.Close()
	weight := model.Tensors["dense_f32"].Data
	if pages, offset, ok := model.MappedTensorPages("dense_f32"); ok {
		// An accelerator can wrap pages and bind the tensor at offset.
		weight = pages[offset : offset+len(weight)]
	}
	fmt.Println(len(weight))
	// Output: 24
}

func ExampleLoadMode() {
	model, err := gguf.OpenRawModel("testdata/sample.gguf", gguf.LoadBuffered)
	if err != nil {
		panic(err)
	}
	defer model.Close()
	_, _, mapped := model.MappedTensorPages("dense_f32")
	fmt.Println(len(model.Tensors["dense_f32"].Data), mapped)
	// Output: 24 false
}

func ExampleRawFileHandle_Fingerprint() {
	model, err := gguf.OpenRaw("testdata/sample.gguf")
	if err != nil {
		panic(err)
	}
	defer model.Close()
	id, err := model.Fingerprint()
	if err != nil {
		panic(err)
	}
	fmt.Println(len(id))
	// Output:
	// 32
}

// Read one row of a matrix from the file instead of the memory mapping.
func ExampleTensorReader() {
	model, err := gguf.OpenRawModel("testdata/sample.gguf")
	if err != nil {
		panic(err)
	}
	defer model.Close()
	files, err := model.OpenTensorReader()
	if err != nil {
		panic(err)
	}
	defer files.Close()
	weight, err := files.Section("dense_f32")
	if err != nil {
		panic(err)
	}
	row := make([]byte, 4*model.Tensors["dense_f32"].Shape[1])
	if _, err := weight.ReadAt(row, int64(len(row))); err != nil {
		panic(err)
	}
	fmt.Println(weight.Size(), len(row), bytes.Equal(row, model.Tensors["dense_f32"].Data[len(row):2*len(row)]))
	// Output: 24 12 true
}

func ExampleQMatMulF32GroupInto() {
	// Products without a half-precision kernel are declined, and the
	// caller computes them with QMatMul.
	x := tensor.New(tensor.F32, tensor.Shape{1, 256})
	weights := []gguf.QuantTensor{{Shape: tensor.Shape{1, 256}, GGType: uint32(gguf.Q8_0)}}
	fmt.Println(gguf.QMatMulF32GroupInto([][]float32{make([]float32, 1)}, x, weights))
	// Output: false
}

func ExampleQMatMulDecodeRows() {
	const n, k = 1, 256
	input := tensor.New(tensor.F32, tensor.Shape{2, k})
	weights, err := gguf.Quantize(tensor.New(tensor.F32, tensor.Shape{n, k}), gguf.Q4_K)
	if err != nil {
		panic(err)
	}
	if y, ok := gguf.QMatMulDecodeRows(input, weights, gguf.Q4_K, n, k); ok {
		fmt.Println(y.Storage().F32())
		return
	}
	// Preserve decode arithmetic on platforms without a matching kernel.
	var result []float32
	for i := range input.Shape()[0] {
		row, err := input.Slice(0, i, i+1)
		if err != nil {
			panic(err)
		}
		y, err := gguf.QMatMul(row, weights, gguf.Q4_K, n, k)
		if err != nil {
			panic(err)
		}
		result = append(result, y.Storage().F32()...)
	}
	fmt.Println(result)
	// Output: [0 0]
}
