package gpu

import (
	"fmt"
	"math"
	"strconv"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// WithMetalCPUExperts runs routing and selected experts on the CPU for
// the listed zero-based Qwen3.5 MoE blocks. Attention, recurrent layers
// and shared experts stay on Metal. Import backend/cpu for host kernels.
func WithMetalCPUExperts(layers []int) MetalBatchOption {
	selected := make(map[int]bool, len(layers))
	for _, i := range layers {
		selected[i] = true
	}
	return func(cfg *metalBatchConfig) { cfg.cpuExperts = selected }
}

// WithQwen35CPUExperts selects zero-based CPU expert blocks for a single
// Qwen3.5 MoE Metal decoder. For batched decoders and memory planning
// use [WithMetalCPUExperts].
func WithQwen35CPUExperts(layers []int) Qwen35MetalOption {
	apply := WithMetalCPUExperts(layers)
	return func(cfg *qwen35MetalConfig) { apply(&cfg.pool) }
}

func (m *ModelMemory) placeCPUExperts(raw *gguf.RawFileHandle, layers map[int]bool) error {
	if len(layers) == 0 {
		return nil
	}
	if m.architecture != "qwen35moe" {
		return fmt.Errorf("nlp/gpu: CPU expert placement requires a qwen35moe checkpoint")
	}
	// Count only checkpoint bytes toward the CPU placement. A mapping can
	// include padding that never belonged to an expert tensor.
	for i := range layers {
		if i < 0 || i >= m.layers {
			return fmt.Errorf("nlp/gpu: CPU expert block %d outside model depth %d", i, m.layers)
		}
		prefix := "blk." + strconv.Itoa(i) + ".ffn_"
		for _, suffix := range []string{"gate_exps.weight", "up_exps.weight", "down_exps.weight", "gate_inp.weight"} {
			name := prefix + suffix
			t, ok := raw.Tensors[name]
			if !ok {
				return fmt.Errorf("nlp/gpu: missing CPU expert tensor %s", name)
			}
			m.HostExpertBytes += int64(len(t.Data))
			m.MetalWeights -= projectionBackingBytes(raw, name, t)
		}
	}
	return nil
}

// UnifiedBudget returns the smaller of available host RAM and the Metal
// working set plus weights placed on the CPU. Both limits are in bytes.
func (m ModelMemory) UnifiedBudget(host, metal int64) int64 {
	host, metal = max(0, host), max(0, metal)
	return min(host, metal+min(max(0, m.HostExpertBytes), math.MaxInt64-metal))
}

type hostExperts struct {
	ctx   *backend.Context
	input []float32
}

func (d *Decoder) recordHostExperts(r recorder, moe *nlp.QuantMoE, in buffer, rows int) error {
	// A host layer consumes the current command buffer immediately.
	// No subsequent token may be staged before its input is known.
	split, ok := r.(interface{ FlushForHost() error })
	if !ok {
		return fmt.Errorf("nlp/gpu: recorder cannot synchronize CPU experts")
	}
	if err := split.FlushForHost(); err != nil {
		return err
	}
	h := d.hostExperts
	n := rows * d.d
	if cap(h.input) < n {
		h.input = make([]float32, n)
	}
	x := h.input[:n]
	if err := in.DownloadF32(x); err != nil {
		return err
	}
	y, err := moe.Forward(h.ctx, tensor.WrapFloat32(tensor.Shape{rows, d.d}, x))
	if err != nil {
		return err
	}
	y = y.Contiguous()
	if err := d.mo.b.UploadF32(y.Storage().F32()[y.Offset():][:n]); err != nil {
		return err
	}
	if err := d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d); err != nil {
		return err
	}
	return recordBarrier(r)
}
