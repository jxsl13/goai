package vision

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

func (l visionBlock) projections() []visionLinear {
	if l.qkv.weight != nil {
		return []visionLinear{l.qkv, l.out, l.up, l.down}
	}
	return []visionLinear{l.q, l.k, l.v, l.out, l.up, l.down}
}

func (m *visionEncoder) deviceWeights(dev visionDevice, raw *gguf.RawFileHandle) (*visionWeights, error) {
	m.residentMu.Lock()
	defer m.residentMu.Unlock()
	if w := m.resident[dev]; w != nil {
		return w, nil
	}
	w := &visionWeights{matrices: make(map[*nn.QuantLinear]gpudecode.Weight), vectors: make(map[*tensor.Tensor]gpudecode.Buffer)}
	for _, l := range m.blocks {
		vectors := []*tensor.Tensor{l.attnNorm.Gamma, l.attnNorm.Beta, l.ffnNorm.Gamma, l.ffnNorm.Beta}
		for _, p := range l.projections() {
			vectors = append(vectors, p.bias)
			matrix, err := dev.MapDecodeWeight(raw, p.name)
			if err != nil {
				_ = w.close()
				return nil, err
			}
			w.matrices[p.weight] = matrix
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
func (m *visionEncoder) recordBlocks(ctx *backend.Context, raw *gguf.RawFileHandle, x *tensor.Tensor, rotary []float32, heads, hidden int) (bool, error) {
	dev, ok := ctx.Backend.(visionDevice)
	rows, width := x.Shape()[0], x.Shape()[1]
	dim := width / heads
	if !ok || !reflect.ValueOf(dev).Comparable() || rows < 32 || dim > 128 ||
		width%8 != 0 || hidden%8 != 0 || rows > math.MaxInt32/4/max(3*width, hidden) {
		return false, nil
	}
	for _, l := range m.blocks {
		for _, p := range l.projections() {
			if p.weight.QT != gguf.F16 {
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
	if m.blocks[0].qkv.weight != nil {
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
	project := func(l visionLinear, in, out gpudecode.Buffer, gelu bool) error {
		w, b := weights.matrices[l.weight], weights.vectors[l.bias]
		if err := r.QMatMulResident(in, w, out, rows); err != nil {
			return err
		}
		if gelu {
			return r.BiasGELUTanh(out, b, out, rows, l.weight.Out)
		}
		return r.AddBias(out, b, out, rows, l.weight.Out)
	}
	residual := func(l visionLinear, in gpudecode.Buffer) error {
		// Q is dead after attention and can hold either residual projection.
		if err := project(l, in, q, false); err != nil {
			return err
		}
		return r.Binary(stream, q, stream, gpudecode.BinaryAdd)
	}
	scale := float32(1 / math.Sqrt(float64(dim)))
	block := func(l visionBlock) error {
		if err := norm(l.attnNorm); err != nil {
			return err
		}
		destinations := [...]gpudecode.Buffer{q, k, v}
		if l.qkv.weight != nil {
			if err := project(l.qkv, tmp, packed, false); err != nil {
				return err
			}
			for j, dst := range destinations {
				if err := r.Copy2D(packed, j*width, 3*width, dst, 0, width, rows, width); err != nil {
					return err
				}
			}
		} else {
			for j, proj := range [...]visionLinear{l.q, l.k, l.v} {
				if err := project(proj, tmp, destinations[j], false); err != nil {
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
		if err := residual(l.out, tmp); err != nil {
			return err
		}
		if err := norm(l.ffnNorm); err != nil {
			return err
		}
		if err := project(l.up, tmp, ff, true); err != nil {
			return err
		}
		return residual(l.down, ff)
	}
	for i, l := range m.blocks {
		if err := block(l); err != nil {
			if errors.Is(err, backend.ErrQuantUnsupported) {
				return false, nil
			}
			return false, fmt.Errorf("vision: record encoder block %d: %w", i, err)
		}
	}
	if err := r.Finish(); err != nil {
		return false, err
	}
	return true, stream.DownloadF32(x.Storage().F32())
}
