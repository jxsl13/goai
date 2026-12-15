package gpu

import (
	"fmt"
	"slices"
)

// WithMetalControlVector steers generation the way llama.cpp's control
// vectors do: after layer i (counted from 0) the decoder adds directions[i]
// to every row's residual stream. Nil or all-zero entries, and entries past
// the last layer, add nothing; every other entry has the model width.
// Combine several vectors, scales and a layer range with
// [github.com/jxsl13/goai/nlp.ControlVector] before passing them here.
func WithMetalControlVector(directions [][]float32) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.controlVector = directions }
}

func activeControlDirection(i int, dir []float32, width int) (bool, error) {
	if !slices.ContainsFunc(dir, func(v float32) bool { return v != 0 }) {
		return false, nil
	}
	if len(dir) != width {
		return false, fmt.Errorf("nlp/gpu: control vector for layer %d has %d values, the model width is %d", i, len(dir), width)
	}
	return true, nil
}

// setupControlVector uploads one direction buffer per steered layer.
func (b *batchedMetalDecoder) setupControlVector(directions [][]float32) error {
	d := b.model
	for i, dir := range directions[:min(len(directions), len(d.blocks))] {
		active, err := activeControlDirection(i, dir, d.d)
		if err != nil {
			return err
		}
		if !active {
			continue
		}
		if b.control == nil {
			b.control = make([]buffer, len(d.blocks))
		}
		buf, err := d.ops.newBuffer(slices.Clone(dir))
		if err != nil {
			return err
		}
		b.control[i] = buf
	}
	return nil
}

// recordControl adds layer's direction to the first rows of the residual
// stream once the layer has written it.
func (b *batchedMetalDecoder) recordControl(r recorder, layer, rows int) error {
	if layer >= len(b.control) || b.control[layer] == nil {
		return nil
	}
	d := b.model
	return firstErr(r.AddBias(d.dx.b, b.control[layer], d.dx.b, rows, d.d), recordBarrier(r))
}

func (b *batchedMetalDecoder) releaseControl() {
	for _, buf := range b.control {
		if buf != nil {
			buf.Release()
		}
	}
	b.control = nil
}
