package gpu

import (
	"io"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
)

// headScreenDevice copies the high bits of an output projection.
type headScreenDevice interface {
	HeadScreenBytes(format uint32, vocab, width int) int64
	NewHeadScreen(weight gpudecode.Weight, data []byte, vocab, width int) (io.Closer, error)
}

type greedyLogitsRecorder interface {
	CanScreenLogits(screen io.Closer, rows int) bool
	GreedyLogits(x buffer, screen io.Closer, out buffer, rows int) error
}

// greedyLogits marks a destination of which only the largest value per row is
// read. The other values may then be negative infinity.
type greedyLogits struct{ buffer }

// WithMetalHeadScreen keeps a copy of the high bits of the output projection.
// Greedy steps read it to find the few tokens that can win, and compute exact
// logits only for them. Steps that need all logits use the full projection.
//
// The selection is statistical. It allows for an error of eight standard
// deviations per token, but a proof that no winner is dropped does not exist.
// The copy takes [ModelMemory.HeadScreen] bytes. Models for which that is zero
// ignore this option.
func WithMetalHeadScreen() MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.headScreen = true }
}

// outputProjection returns the file tensor behind a model's output logits.
func outputProjection(raw *gguf.RawFileHandle) (gguf.QuantTensor, bool) {
	t, ok := raw.Tensors["output.weight"]
	if !ok {
		t, ok = raw.Tensors["token_embd.weight"]
	}
	return t, ok && len(t.Shape) == 2
}

func headScreenBytes(raw *gguf.RawFileHandle) int64 {
	t, ok := outputProjection(raw)
	if _, bias := raw.Tensors["output.bias"]; !ok || bias {
		return 0
	}
	factory, err := metalFactory()
	if err != nil {
		return 0
	}
	dev, ok := factory.(headScreenDevice)
	if !ok {
		return 0
	}
	return dev.HeadScreenBytes(t.GGType, t.Shape[0], t.Shape[1])
}

// setupHeadScreen copies the bits once. An MTP head that projects
// with the same tensor shares the copy.
func (b *batchedMetalDecoder) setupHeadScreen(raw *gguf.RawFileHandle) error {
	d := b.model
	out, ok := d.out.(quantLinear)
	if !ok || out.float32Projection || d.outBias != nil || headScreenBytes(raw) == 0 {
		return nil
	}
	t, _ := outputProjection(raw)
	if t.Shape[0] != d.v || t.Shape[1] != d.d {
		return nil
	}
	factory, err := metalFactory()
	if err != nil {
		return err
	}
	screen, err := factory.(headScreenDevice).NewHeadScreen(out.w, t.Data, d.v, d.d)
	if err != nil {
		return err
	}
	d.headScreen = screen
	return nil
}

// recordGreedyLogits reports whether it recorded a screened projection.
func (d *Decoder) recordGreedyLogits(r recorder, normalized, logits buffer, rows int) (bool, error) {
	if d.headScreen == nil {
		return false, nil
	}
	path, ok := r.(greedyLogitsRecorder)
	if !ok || !path.CanScreenLogits(d.headScreen, rows) {
		return false, nil
	}
	return true, path.GreedyLogits(normalized, d.headScreen, logits, rows)
}

func (b *batchedMetalDecoder) needsEmptyCalibrationAnchor() bool {
	return b.model.headScreen != nil
}
