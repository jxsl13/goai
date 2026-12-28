package gpu

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mlxbank"
)

// WithMetalExpertStream keeps only the given number of experts per Qwen3.5 MoE
// layer in Metal memory and reads the others from the checkpoint file when a
// token selects them. Every selected expert is computed, so this changes speed
// and not the model. Each layer waits for its router, so use it only for
// models that do not fit. Zero keeps all experts in memory.
// Grouped and indexed projections can round differently. Wide Q8_0
// batches use grouped projections at every partial cache size.
//
// Pass the same option to [ProfileGGUF], or see [ModelMemory.StreamExperts].
func WithMetalExpertStream(slots int) MetalBatchOption {
	return func(cfg *metalBatchConfig) { cfg.expertSlots = slots }
}

type expertStreamDevice interface {
	NewExpertStream(model *gguf.RawFileHandle, slots int) (gpudecode.ExpertStream, error)
}

// expertMemory is the size of the routed experts of a model.
type expertMemory struct {
	shared        int64 // MLX4 bytes already allocated by the host and shared with Metal
	experts, topK int
	q4Gate        bool // all target gate banks use Q4_K
	allQ8         bool // all target expert projections use Q8_0
	// slot and draftSlot are the bytes of one expert in every target layer and
	// in the layers of the next-token predictor.
	slot, draftSlot int64
	mapped          int64 // Metal memory of the complete target layers
	row             int64 // activations of one token
}

// routedExperts returns the experts of a Qwen3.5 MoE checkpoint.
func routedExperts(raw *gguf.RawFileHandle, layers, topK int) expertMemory {
	m := expertMemory{topK: topK, q4Gate: true, allQ8: true}
	var mlx bool
	for name, t := range raw.Tensors {
		key, block := strings.CutPrefix(name, "blk.")
		index, kind, _ := strings.Cut(key, ".")
		layer, err := strconv.Atoi(index)
		if !block || err != nil || len(t.Shape) != 3 ||
			kind != "ffn_gate_exps.weight" && kind != "ffn_up_exps.weight" && kind != "ffn_down_exps.weight" {
			continue
		}
		mlx = mlx || t.GGType == uint32(gguf.MLX4)
		m.experts = t.Shape[0]
		size := int64(len(t.Data) / t.Shape[0])
		if layer >= layers {
			m.draftSlot += size
			continue
		}
		if t.GGType != uint32(gguf.Q8_0) {
			m.allQ8 = false
		}
		if kind == "ffn_gate_exps.weight" && t.GGType != uint32(gguf.Q4_K) {
			m.q4Gate = false
		}
		if t.GGType == uint32(gguf.MLX4) && mlxbank.Shareable(t.Data) {
			m.shared += int64(len(t.Data))
		}
		m.slot += size
		m.mapped += projectionBackingBytes(raw, name, t)
		if kind == "ffn_down_exps.weight" {
			m.row = 4 * int64(topK) * int64(t.Shape[1]+t.Shape[2]+4)
		}
	}
	// MLX tensors have no GGUF file offsets for on-demand reads.
	if mlx {
		m.slot, m.draftSlot = 0, 0
	}
	return m
}

// ExpertSlotBytes returns the memory for one expert in each layer and the
// number of experts per layer. Zero means that [WithMetalExpertStream] does
// not support the model.
func (m ModelMemory) ExpertSlotBytes() (size int64, experts int) {
	if m.routed.slot == 0 {
		return 0, 0
	}
	return m.routed.slot, m.routed.experts
}

// StreamExperts returns the memory of the model with [WithMetalExpertStream].
func (m ModelMemory) StreamExperts(slots int) (ModelMemory, error) {
	e := m.routed
	if e.slot == 0 {
		return m, fmt.Errorf("nlp/gpu: %s experts cannot be read on demand", m.architecture)
	}
	if m.HostExpertBytes > 0 {
		return m, fmt.Errorf("nlp/gpu: experts read on demand cannot be combined with experts on the CPU")
	}
	// All experts of one token must fit.
	if least := max(2, e.topK); slots < least || slots > e.experts {
		return m, fmt.Errorf("nlp/gpu: %d expert slots outside [%d,%d]", slots, least, e.experts)
	}
	m.MetalWeights += e.slot*int64(slots) - e.mapped
	m.Weights -= (e.slot + e.draftSlot) * int64(e.experts-slots)
	m.ScratchPerRow += e.row
	// A wider batch can force an indexed projection into a grouped
	// product with different rounding. Only reserve merge space for
	// formats that can group a single chunk on their own.
	if !e.q4Gate && (!e.allQ8 || slots == e.experts) {
		m.MergedExpertRow = 0
	}
	return m, nil
}

// streamExperts replaces the complete expert banks of ops.
func (ops *backendOps) streamExperts(dev gpudecode.MetalFactory, raw *gguf.RawFileHandle, slots int) (gpudecode.ExpertStream, error) {
	factory, ok := dev.(expertStreamDevice)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver cannot read experts on demand")
	}
	stream, err := factory.NewExpertStream(raw, slots)
	if err != nil {
		return nil, err
	}
	ops.uploadMoEExperts = func(layer int, _ []gpudecode.MoEExpert, _, _ int, _, _ uint32) (qweight, error) {
		prefix := fmt.Sprintf("blk.%d.ffn_", layer)
		return stream.MapExperts([3]string{
			prefix + "gate_exps.weight", prefix + "up_exps.weight", prefix + "down_exps.weight",
		})
	}
	// Every layer needs the result of its router on the host.
	ops.asyncEncode = false
	return stream, nil
}

// waitsForHost reports whether a step consists of several command buffers
// because the host computes or loads something for a layer.
func (d *Decoder) waitsForHost() bool { return d.hostExperts != nil || d.expertStream != nil }

// expertStats needs no lock, so that it does not wait for a running step.
func (b *batchedMetalDecoder) expertStats() (stats gpudecode.ExpertStreamStats) {
	if b.experts != nil {
		stats = b.experts.Stats()
	}
	return stats
}
