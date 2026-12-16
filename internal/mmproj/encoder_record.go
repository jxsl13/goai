package mmproj

import (
	"errors"
	"fmt"
	"math"
	"reflect"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type visionDevice interface {
	gpudecode.RecorderFactory
	NewDecodeF32Zeros(int) (gpudecode.Buffer, error)
	MapDecodeWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
}

type visionRecorder interface {
	gpudecode.Recorder
	VisionAttention(q, k, v, out gpudecode.Buffer, rows, heads, dim int, scale float32) error
	VisionRotary(queries, keys, angles gpudecode.Buffer, rows, heads, kvHeads, dim, half int) error
	BiasGELU(x, b, o gpudecode.Buffer, rows, n int) error
	BiasGELUTanh(x, b, o gpudecode.Buffer, rows, n int) error
}

// visionWeights owns immutable device views for the projector lifetime.
// Project holds m.mu for reading through completion of the command buffer.
type visionWeights struct {
	matrices map[*nn.QuantLinear]gpudecode.Weight
	vectors  map[*tensor.Tensor]gpudecode.Buffer
}

func (w *visionWeights) close() error {
	var err error
	for _, v := range w.vectors {
		v.Release()
	}
	for _, m := range w.matrices {
		err = errors.Join(err, m.Close())
	}
	return err
}

func (l Block) projections() []Linear {
	if l.QKV.Weight != nil {
		return []Linear{l.QKV, l.Out, l.Up, l.Down}
	}
	return []Linear{l.Q, l.K, l.V, l.Out, l.Up, l.Down}
}

func (m *Encoder) deviceWeights(dev visionDevice, raw *gguf.RawFileHandle) (*visionWeights, error) {
	m.residentMu.Lock()
	defer m.residentMu.Unlock()
	if w := m.resident[dev]; w != nil {
		return w, nil
	}
	w := &visionWeights{matrices: make(map[*nn.QuantLinear]gpudecode.Weight), vectors: make(map[*tensor.Tensor]gpudecode.Buffer)}
	for _, l := range m.Blocks {
		vectors := []*tensor.Tensor{l.AttnNorm.Gamma, l.AttnNorm.Beta, l.FFNNorm.Gamma, l.FFNNorm.Beta}
		for _, p := range l.projections() {
			vectors = append(vectors, p.Bias)
			matrix, err := dev.MapDecodeWeight(raw, p.Name)
			if err != nil {
				_ = w.close()
				return nil, err
			}
			w.matrices[p.Weight] = matrix
		}
		for _, t := range vectors {
			b, err := dev.NewDecodeBuffer(t.Storage().F32())
			if err != nil {
				_ = w.close()
				return nil, err
			}
			w.vectors[t] = b
		}
	}
	if m.resident == nil {
		m.resident = make(map[visionDevice]*visionWeights)
	}
	m.resident[dev] = w
	return w, nil
}

// recordBlocks keeps the residual stream on the device until the last block.
// Scratch buffers belong to this projection, so concurrent images cannot alias.
func (m *Encoder) recordBlocks(ctx *backend.Context, raw *gguf.RawFileHandle, x *tensor.Tensor, rotary []float32, heads, hidden int) (bool, error) {
	dev, ok := ctx.Backend.(visionDevice)
	rows, width := x.Shape()[0], x.Shape()[1]
	dim := width / heads
	if !ok || !reflect.ValueOf(dev).Comparable() || rows < 32 || dim > 128 ||
		width%8 != 0 || hidden%8 != 0 || rows > math.MaxInt32/4/max(3*width, hidden) {
		return false, nil
	}
	for _, l := range m.Blocks {
		for _, p := range l.projections() {
			if p.Weight.QT != gguf.F16 && !(l.ExactGELU && p.Weight.QT == gguf.BF16) {
				return false, nil
			}
		}
	}
	buffers := make([]gpudecode.Buffer, 0, 8)
	defer func() {
		for _, b := range buffers {
			b.Release()
		}
	}()
	rec, err := dev.NewDecodeRecorder()
	if err != nil {
		return false, err
	}
	defer rec.Free()
	r, ok := rec.(visionRecorder)
	if !ok {
		return false, nil
	}
	weights, err := m.deviceWeights(dev, raw)
	if errors.Is(err, backend.ErrQuantUnsupported) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	keep := func(b gpudecode.Buffer, e error) gpudecode.Buffer {
		if e != nil {
			err = e
			return nil
		}
		buffers = append(buffers, b)
		return b
	}
	scratch := func(n int) gpudecode.Buffer {
		if err != nil {
			return nil
		}
		return keep(dev.NewDecodeF32Zeros(rows * n))
	}
	stream := keep(dev.NewDecodeBuffer(x.Storage().F32()))
	var angles, packed gpudecode.Buffer
	if rotary != nil {
		angles = keep(dev.NewDecodeBuffer(rotary))
	}
	if m.Blocks[0].QKV.Weight != nil {
		packed = scratch(3 * width)
	}
	tmp, ff := scratch(width), scratch(hidden)
	q, k, v := scratch(width), scratch(width), scratch(width)
	if err != nil {
		return false, err
	}
	norm := func(l *nn.LayerNorm) error {
		return r.LayerNorm(stream, weights.vectors[l.Gamma], weights.vectors[l.Beta], tmp, rows, width, float32(l.Eps))
	}
	project := func(l Linear, in, out gpudecode.Buffer, gelu, exact bool) error {
		w, b := weights.matrices[l.Weight], weights.vectors[l.Bias]
		if err := r.QMatMulResident(in, w, out, rows); err != nil {
			return err
		}
		if gelu && exact {
			return r.BiasGELU(out, b, out, rows, l.Weight.Out)
		}
		if gelu {
			return r.BiasGELUTanh(out, b, out, rows, l.Weight.Out)
		}
		return r.AddBias(out, b, out, rows, l.Weight.Out)
	}
	residual := func(l Linear, in gpudecode.Buffer) error {
		// Q is dead after attention and can hold either residual projection.
		if err := project(l, in, q, false, false); err != nil {
			return err
		}
		return r.Binary(stream, q, stream, gpudecode.BinaryAdd)
	}
	scale := float32(1 / math.Sqrt(float64(dim)))
	block := func(l Block) error {
		if err := norm(l.AttnNorm); err != nil {
			return err
		}
		destinations := [...]gpudecode.Buffer{q, k, v}
		if l.QKV.Weight != nil {
			if err := project(l.QKV, tmp, packed, false, false); err != nil {
				return err
			}
			for j, dst := range destinations {
				if err := r.Copy2D(packed, j*width, 3*width, dst, 0, width, rows, width); err != nil {
					return err
				}
			}
		} else {
			for j, proj := range [...]Linear{l.Q, l.K, l.V} {
				if err := project(proj, tmp, destinations[j], false, false); err != nil {
					return err
				}
			}
		}
		if rotary != nil {
			if err := r.VisionRotary(q, k, angles, rows, heads, heads, dim, dim/2); err != nil {
				return err
			}
		}
		if err := r.VisionAttention(q, k, v, tmp, rows, heads, dim, scale); err != nil {
			return err
		}
		if err := residual(l.Out, tmp); err != nil {
			return err
		}
		if err := norm(l.FFNNorm); err != nil {
			return err
		}
		if err := project(l.Up, tmp, ff, true, l.ExactGELU); err != nil {
			return err
		}
		return residual(l.Down, ff)
	}
	for i, l := range m.Blocks {
		if err := block(l); err != nil {
			if errors.Is(err, backend.ErrQuantUnsupported) {
				return false, nil
			}
			return false, fmt.Errorf("mmproj: record encoder block %d: %w", i, err)
		}
	}
	if err := r.Finish(); err != nil {
		return false, err
	}
	return true, stream.DownloadF32(x.Storage().F32())
}
