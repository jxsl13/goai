package gpudecode

import "github.com/jxsl13/goai/tensor"

// CUDAFactory provides the model recorder and resident weight formats used by CUDA decoders.
type CUDAFactory interface {
	RecorderFactory
	QuantizeDecodeQ8(w *tensor.Tensor) (Weight, error)
	QuantizeDecodeQ4K(w *tensor.Tensor) (Weight, error)
}
