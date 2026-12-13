//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/denseprojection"
	"github.com/jxsl13/goai/tensor"
)

var _ gpudecode.CUDAFactory = Backend{}

// SupportsPackedSwiGLU reports that the decode recorder accepts a single
// packed gate/up projection and can activate its two halves on device.
func (Backend) SupportsPackedSwiGLU() bool { return true }

// NewDecodeBuffer uploads a flat float32 buffer for recorded model operations.
func (Backend) NewDecodeBuffer(data []float32) (gpudecode.Buffer, error) {
	b, err := NewDeviceBufferF32(data)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// NewDecodeRecorder starts a model recorder on the CUDA work stream.
func (Backend) NewDecodeRecorder() (gpudecode.Recorder, error) {
	r, err := NewRecorder()
	if err != nil {
		return nil, err
	}
	return decodeRecorder{r}, nil
}

// QuantizeDecodeQ8 uploads a model projection in resident Q8_0 format.
func (Backend) QuantizeDecodeQ8(w *tensor.Tensor) (gpudecode.Weight, error) {
	resident, err := NewResidentBQ8(w)
	if err != nil {
		return nil, err
	}
	return resident, nil
}

// QuantizeDecodeQ4K uploads a model projection in resident Q4_K format.
func (Backend) QuantizeDecodeQ4K(w *tensor.Tensor) (gpudecode.Weight, error) {
	resident, err := newModelQ4KWeight(w)
	if err != nil {
		return nil, err
	}
	return resident, nil
}

// newModelQ4KWeight encodes each output row independently. Model projections
// are [K,N], whereas the GGUF super-blocks are laid out in [N,K] order.
func newModelQ4KWeight(w *tensor.Tensor) (*ResidentBQ4K, error) {
	if w == nil || w.Ndim() != 2 {
		return nil, fmt.Errorf("cuda: Q4_K model projection must be rank two")
	}
	k, n := w.Shape()[0], w.Shape()[1]
	if k%256 != 0 {
		return nil, fmt.Errorf("cuda: Q4_K needs K%%256==0, got K=%d (weight %dx%d)", k, k, n)
	}
	rows, err := w.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	blocks, err := gguf.Quantize(rows, gguf.Q4_K)
	if err != nil {
		return nil, err
	}
	return NewResidentBQ4KFromBlocks(blocks, k, n)
}

// UploadDecodeWeight keeps supported GGUF blocks in their native resident
// format. If the native upload fails, the decoder falls back to Q8_0.
func (Backend) UploadDecodeWeight(data []byte, qt uint32, n, k int) (gpudecode.Weight, error) {
	switch format := gguf.QuantType(qt); format {
	case gguf.F16, gguf.F32:
		dense, err := denseprojection.Upload(data, format, n, k, Backend{}.NewDecodeBuffer)
		if err != nil {
			return nil, err
		}
		return dense, nil
	}

	var native gpudecode.Weight
	var err error
	if k%256 == 0 {
		switch gguf.QuantType(qt) {
		case gguf.Q2_K:
			native, err = NewResidentBQ2KFromBlocks(data, k, n)
		case gguf.Q3_K:
			native, err = NewResidentBQ3KFromBlocks(data, k, n)
		case gguf.Q4_K:
			native, err = NewResidentBQ4KFromBlocks(data, k, n)
		case gguf.Q5_K:
			native, err = NewResidentBQ5KFromBlocks(data, k, n)
		case gguf.Q6_K:
			native, err = NewResidentBQ6KFromBlocks(data, k, n)
		}
	}
	if gguf.QuantType(qt) == gguf.Q8_0 && k%32 == 0 {
		native, err = NewResidentBQ8FromBlocks(data, k, n)
	}
	if native != nil && err == nil {
		return native, nil
	}
	f32, err := (gguf.QuantTensor{Data: data, GGType: qt, Shape: tensor.Shape{n, k}}).Dequantize()
	if err != nil {
		return nil, fmt.Errorf("cuda: dequant qt=%d [%d,%d]: %w", qt, n, k, err)
	}
	input, err := f32.Transpose(0, 1)
	if err != nil {
		return nil, fmt.Errorf("cuda: weight transpose: %w", err)
	}
	weight, err := NewResidentBQ8(input)
	if err != nil {
		return nil, fmt.Errorf("cuda: Q8 upload: %w", err)
	}
	return weight, nil
}
