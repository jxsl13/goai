//go:build cuda && cgo && (linux || windows)

package cuda

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

var _ gpudecode.BatchedQuantizedLlamaProvider = Backend{}

type batchQuantProjection struct {
	ResidentQuant
	width int
}

func (w batchQuantProjection) MatMulDevice(a *DeviceF32) (*DeviceF32, error) {
	out, err := NewDeviceF32(a.rows, w.width)
	if err != nil {
		return nil, err
	}
	if wmma, ok := w.ResidentQuant.(interface {
		QMatMulWMMAInto(a, out *DeviceF32) error
	}); ok && a.rows >= q4kWMMAThreshold && a.rows%16 == 0 &&
		a.cols%16 == 0 && w.width%16 == 0 && a.cols <= math.MaxInt32/w.width {
		if err := wmma.QMatMulWMMAInto(a, out); err == nil {
			return out, nil
		}
	}
	if err := w.QMatMulInto(a, out); err != nil {
		out.Free()
		return nil, err
	}
	return out, nil
}

func (w batchQuantProjection) MatMulF16(a *DeviceF16) (*DeviceF16, error) {
	input, err := a.ToF32()
	if err != nil {
		return nil, err
	}
	defer input.Free()
	out, err := w.MatMulDevice(input)
	if err != nil {
		return nil, err
	}
	defer out.Free()
	return F16FromF32(out)
}

func uploadBatchProjection(qt gguf.QuantTensor, in, out, rotaryDim int) (batchProjection, error) {
	if len(qt.Shape) != 2 || qt.Shape[0] != out || qt.Shape[1] != in || in < 1 || out < 1 ||
		len(qt.Data) > math.MaxInt32 || in > math.MaxInt32/out {
		return nil, fmt.Errorf("invalid projection shape %v, expected [%d,%d]", qt.Shape, out, in)
	}
	if err := qt.GatherRowsF32(nil, nil); err != nil {
		return nil, err
	}
	if rotaryDim != 0 {
		// Move complete encoded rows from adjacent rotary pairs to split halves.
		stride := len(qt.Data) / out
		data := make([]byte, len(qt.Data))
		for row := range out {
			head, channel := row/rotaryDim, row%rotaryDim
			dst := head*rotaryDim + channel/2 + channel%2*(rotaryDim/2)
			copy(data[dst*stride:][:stride], qt.Data[row*stride:][:stride])
		}
		qt.Data = data
	}
	var resident ResidentQuant
	var err error
	switch gguf.QuantType(qt.GGType) {
	case gguf.F32, gguf.F16, gguf.BF16:
		matrix, err := qt.Dequantize()
		if err != nil {
			return nil, err
		}
		transposed, err := matrix.Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		weight, err := NewResidentBF16(transposed)
		if err != nil {
			return nil, err
		}
		return weight, nil
	case gguf.Q8_0:
		resident, err = NewResidentBQ8FromBlocks(qt.Data, in, out)
	default:
		resident, err = NewResidentQuant(qt)
	}
	if err != nil {
		return nil, err
	}
	return batchQuantProjection{ResidentQuant: resident, width: out}, nil
}

// NewBatchedQuantizedLlama uploads packed GGUF projections and creates a paged KV cache.
func (Backend) NewBatchedQuantizedLlama(m gpudecode.QuantizedLlamaWeights, maxSeqs, maxLen int, int8KV bool) (gpudecode.BatchedLlama, error) {
	kv := m.KVHeads
	if kv == 0 {
		kv = m.Heads
	}
	d, err := newBatchedLlamaGeometry(m.Dim, m.Heads, kv, m.Vocab, maxSeqs, maxLen, len(m.Blocks), m.Eps)
	if err != nil {
		return nil, err
	}
	if m.GatherEmbedding == nil {
		return nil, fmt.Errorf("cuda: batched Llama requires an embedding gather")
	}
	d.int8KV = int8KV
	d.gatherEmbedding = m.GatherEmbedding
	if err := d.loadQuantized(m, maxSeqs); err != nil {
		d.Close()
		return nil, err
	}
	return d, nil
}

func (d *batchedLlamaF16) loadQuantized(m gpudecode.QuantizedLlamaWeights, maxSeqs int) error {
	uploadNorm := func(norm *tensor.Tensor) (*ResidentVec, error) {
		if norm == nil || norm.Ndim() != 1 || norm.Shape()[0] != d.dim {
			return nil, fmt.Errorf("expected a norm with %d gains", d.dim)
		}
		return NewResidentVec(norm.Cast(tensor.F32))
	}
	var err error
	if d.fnorm, err = uploadNorm(m.Norm); err != nil {
		return fmt.Errorf("cuda: output norm: %w", err)
	}
	if d.outW, err = uploadBatchProjection(m.Out, d.dim, d.vocab, 0); err != nil {
		return fmt.Errorf("cuda: output projection: %w", err)
	}

	kvWidth := d.kv * d.hd
	for i, b := range m.Blocks {
		layer := &b4Layer{}
		d.layers[i] = layer
		if layer.gA, err = uploadNorm(b.AttnNorm); err != nil {
			return fmt.Errorf("cuda: layer %d attention norm: %w", i, err)
		}
		if layer.gF, err = uploadNorm(b.FFNNorm); err != nil {
			return fmt.Errorf("cuda: layer %d feed-forward norm: %w", i, err)
		}
		if len(b.Gate.Shape) != 2 {
			return fmt.Errorf("cuda: layer %d gate projection must have rank two", i)
		}
		hidden, rotaryDim := b.Gate.Shape[0], 0
		if b.InterleavedRotary {
			rotaryDim = d.hd
		}
		if hidden < 1 || maxSeqs > math.MaxInt32/hidden {
			return fmt.Errorf("cuda: layer %d feed-forward width %d exceeds device indexing limits", i, hidden)
		}
		for _, proj := range [...]struct {
			name         string
			dst          *batchProjection
			weights      gguf.QuantTensor
			in, out, rot int
		}{
			{"query", &layer.wq, b.Wq, d.dim, d.dim, rotaryDim},
			{"key", &layer.wk, b.Wk, d.dim, kvWidth, rotaryDim},
			{"value", &layer.wv, b.Wv, d.dim, kvWidth, 0},
			{"attention output", &layer.wo, b.Wo, d.dim, d.dim, 0},
			{"gate", &layer.wg, b.Gate, d.dim, hidden, 0},
			{"up", &layer.wu, b.Up, d.dim, hidden, 0},
			{"down", &layer.wd, b.Down, hidden, d.dim, 0},
		} {
			*proj.dst, err = uploadBatchProjection(proj.weights, proj.in, proj.out, proj.rot)
			if err != nil {
				return fmt.Errorf("cuda: layer %d %s projection: %w", i, proj.name, err)
			}
		}
	}
	return d.initKV(maxSeqs, m.RopeBase)
}
