package denseprojection

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend/gpudecode"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Projection holds a [K,N] float32 projection for recorders with a
// native dense multiply. Half weights widen exactly during upload.
type Projection struct {
	buffer gpudecode.Buffer
	k, n   int
}

// Upload prepares a GGUF F16 or F32 matrix for a dense recorder.
func Upload(data []byte, qt gguf.QuantType, n, k int, upload func([]float32) (gpudecode.Buffer, error)) (*Projection, error) {
	element := 4
	switch qt {
	case gguf.F16:
		element = 2
	case gguf.F32:
	default:
		return nil, fmt.Errorf("gpudecode: unsupported dense weight format %d", qt)
	}
	if k <= 0 || n <= 0 || k > math.MaxInt32/n || len(data)%element != 0 || len(data)/element != n*k {
		return nil, fmt.Errorf("gpudecode: invalid dense weight %dx%d with %d bytes", n, k, len(data))
	}
	rows, err := (gguf.QuantTensor{Data: data, GGType: uint32(qt), Shape: tensor.Shape{n, k}}).Dequantize()
	if err != nil {
		return nil, err
	}
	layout, err := rows.Transpose(0, 1)
	if err != nil {
		return nil, err
	}
	buf, err := upload(layout.Contiguous().Storage().F32())
	if err != nil {
		return nil, err
	}
	return &Projection{buffer: buf, k: k, n: n}, nil
}

// Record enqueues the projection using the recorder's dense matrix multiply.
func (w *Projection) Record(r gpudecode.Recorder, input, output gpudecode.Buffer, rows int) error {
	if w.buffer == nil {
		return fmt.Errorf("gpudecode: dense projection is closed")
	}
	return r.MatMul(input, w.buffer, output, rows, w.k, w.n)
}

// Close releases the uploaded projection.
func (w *Projection) Close() error {
	if w.buffer != nil {
		w.buffer.Release()
		w.buffer = nil
	}
	return nil
}
