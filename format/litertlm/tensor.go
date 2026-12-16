package litertlm

import (
	"errors"
	"math"
)

// Tensor describes a TFLite tensor. Indices are local to the subgraph.
// For blockwise quantization, scales and optional zero points are other tensors.
type Tensor struct {
	Graph                   string    // Subgraph name.
	GraphIndex, Index       int       // Subgraph and tensor indices.
	Name                    string    // Tensor name as exported.
	Shape                   []int32   // Dimensions in TFLite order.
	Type                    uint8     // TFLite TensorType (e.g. INT8 = 9, INT4 = 17).
	Buffer                  uint32    // Index into Model.buffers.
	ExternalID              uint32    // External buffer identifier, zero for internal storage.
	Group, Packing          string    // External buffer group and packing scheme.
	Offset, Length          int64     // Bytes in the named external group or model section.
	Axis                    int32     // Quantized dimension.
	Scales                  []float32 // Inline quantization scales.
	ZeroPoints              []int64   // Inline quantization zero points.
	Details                 uint8     // TFLite QuantizationDetails union tag.
	BlockShape              []int32   // Multidimensional block extents, when provided.
	BlockSize               int32     // Number of values per quantization block.
	ScaleTensor, ZeroTensor int32     // Indices for blockwise quantization, or -1.
}

type storage struct {
	group, packing string
	offset, length int64
}

func (t table) ints(field int64) []int32 {
	p, n := t.vector(field, 4)
	if n > 1024 {
		t.f.err = errFlat
		return nil
	}
	a := make([]int32, n)
	for i := range a {
		a[i] = int32(t.f.number(p+4*int64(i), 4))
	}
	return a
}

func (x *Tensor) quantization(q table, count int) error {
	x.Axis = int32(q.num(6, 4))
	p, n := q.vector(2, 4)
	if n > 1<<20 {
		return errFlat
	}
	if n > 0 {
		x.Scales = make([]float32, n)
		for i := range x.Scales {
			x.Scales[i] = math.Float32frombits(uint32(q.f.number(p+4*int64(i), 4)))
		}
	}
	p, n = q.vector(3, 8)
	if n > 1<<20 {
		return errFlat
	}
	if n > 0 {
		x.ZeroPoints = make([]int64, n)
		for i := range x.ZeroPoints {
			x.ZeroPoints[i] = int64(q.f.number(p+8*int64(i), 8))
		}
	}
	x.Details = uint8(q.num(4, 1))
	if x.Details == 2 {
		block := q.child(5)
		x.ScaleTensor = int32(block.num(0, 4))
		x.ZeroTensor = int32(block.num(1, 4))
		x.BlockSize = int32(block.num(2, 4))
		x.BlockShape = block.ints(3)
		if block.pos == 0 || x.BlockSize < 0 || (x.BlockSize == 0 && len(x.BlockShape) == 0) || x.ScaleTensor < 0 || int(x.ScaleTensor) >= count || x.ZeroTensor < -1 || int(x.ZeroTensor) >= count {
			return errFlat
		}
	}
	return q.f.err
}

func (t table) externalBuffers() (map[uint32]storage, error) {
	var groups []string
	err := t.each(8, func(_ int, g table) error {
		groups = append(groups, g.text(0))
		return g.f.err
	})
	if err != nil {
		return nil, err
	}
	out := make(map[uint32]storage)
	err = t.each(9, func(_ int, b table) error {
		id, group := uint32(b.num(0, 4)), b.num(1, 4)
		if _, dup := out[id]; dup || group >= uint64(len(groups)) {
			return errFlat
		}
		v := storage{groups[group], b.text(4), int64(b.num(2, 8)), int64(b.num(3, 8))}
		if v.offset < 0 || v.length < 0 || v.offset > math.MaxInt64-v.length {
			return errFlat
		}
		out[id] = v
		return b.f.err
	})
	return out, err
}

// Tensors visits a TFLiteModel section in subgraph order. It skips weight
// payloads using bounded read-ahead. Check external offsets against the selected
// weights section before use. Returning an error stops the walk.
func (s Section) Tensors(visit func(Tensor) error) error {
	if s.Kind != TFLiteModel || s.data == nil || visit == nil {
		return errors.New("litertlm: expected a TFLite model and visitor")
	}
	f := flat{r: s.data, size: s.data.Size(), budget: 64 << 20}
	if string(f.bytes(4, 4)) != "TFL3" {
		return errors.New("litertlm: invalid TFLite identifier")
	}
	model := f.tableAt(0)
	if model.num(0, 4) != 3 {
		return errors.New("litertlm: unsupported TFLite version")
	}
	external, err := model.externalBuffers()
	if err != nil {
		return err
	}
	buffers, count := model.vector(4, 4)
	if model.field(2, 4) == 0 {
		return errFlat
	}
	return model.each(2, func(gi int, g table) error {
		name := g.text(4)
		pos, n := g.vector(0, 4)
		for i := range n {
			t := f.tableAt(pos + 4*int64(i))
			x := Tensor{
				Graph: name, GraphIndex: gi, Index: i,
				Shape: t.ints(0), Name: t.text(3), Type: uint8(t.num(1, 1)),
				Buffer: uint32(t.num(2, 4)), ExternalID: uint32(t.num(10, 4)),
				ScaleTensor: -1, ZeroTensor: -1,
			}
			if f.err != nil {
				return f.err
			}
			if x.ExternalID != 0 {
				v, ok := external[x.ExternalID]
				if !ok {
					return errFlat
				}
				x.Group, x.Packing, x.Offset, x.Length = v.group, v.packing, v.offset, v.length
			} else {
				if uint64(x.Buffer) >= uint64(count) {
					return errFlat
				}
				b := f.tableAt(buffers + 4*int64(x.Buffer))
				if p := b.field(0, 4); p != 0 {
					v := f.indirect(p)
					x.Offset, x.Length = v+4, int64(f.number(v, 4))
				} else {
					x.Offset, x.Length = int64(b.num(1, 8)), int64(b.num(2, 8))
				}
				if x.Offset < 0 || x.Length < 0 || x.Offset > f.size-x.Length {
					return errFlat
				}
			}
			if err := x.quantization(t.child(4), n); err != nil {
				return err
			}
			if err := visit(x); err != nil {
				return err
			}
		}
		return f.err
	})
}
