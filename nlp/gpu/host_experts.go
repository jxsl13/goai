package gpu

import (
	"fmt"
	"slices"
	"strconv"

	"github.com/jxsl13/goai/format/gguf"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// hostSyncRecorder pauses the GPU at a recorded point and runs host work
// there, after every earlier operation and before every later one.
type hostSyncRecorder interface {
	HostSync(func() error) error
}

// hostExperts runs one layer's routed experts on the CPU from the mapped
// GGUF bytes, so their weights stay outside the Metal working set.
type hostExperts struct {
	moe  *nlp.QuantMoE
	ctx  *backend.Context
	dim  int
	x, y []float32
}

func newHostExperts(moe *nlp.QuantMoE, dim int) (*hostExperts, error) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: host experts need the CPU backend")
	}
	return &hostExperts{moe: moe, ctx: backend.NewContext().WithBackend(cpu), dim: dim}, nil
}

// run writes the routed expert mix of in's first rows into out.
func (h *hostExperts) run(in, out buffer, rows int) error {
	n := rows * h.dim
	if cap(h.x) < n {
		h.x, h.y = make([]float32, n), make([]float32, n)
	}
	x, y := h.x[:n], h.y[:n]
	if err := in.DownloadF32(x); err != nil {
		return err
	}
	mixed, err := h.moe.ForwardRouted(h.ctx, tensor.WrapFloat32(tensor.Shape{rows, h.dim}, x))
	if err != nil {
		return err
	}
	if mixed.Dtype() != tensor.F32 {
		mixed = mixed.Cast(tensor.F32)
	}
	mixed = mixed.Contiguous()
	copy(y, mixed.Storage().F32()[mixed.Offset():mixed.Offset()+n])
	return out.UploadF32(y)
}

// recordHostExperts adds the layer's routed experts, computed on the host,
// to the residual stream.
func (d *Decoder) recordHostExperts(r recorder, h *hostExperts, in buffer, rows int) error {
	sync, ok := r.(hostSyncRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "host experts")
	}
	return firstErr(
		recordBarrier(r),
		sync.HostSync(func() error { return h.run(in, d.mo.b, rows) }),
		d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d),
		recordBarrier(r),
	)
}

// hostExpertArchitectures lists the decoders that can keep routed experts on
// the CPU.
var hostExpertArchitectures = []string{"qwen35moe"}

func supportsHostExperts(raw *gguf.RawFileHandle) bool {
	arch, _ := raw.Metadata["general.architecture"].(string)
	return slices.Contains(hostExpertArchitectures, arch)
}

// keepExpertsOnHost removes the routed expert tensors of the first layers
// from the Metal weights. They stay mapped in host memory.
func (m *ModelMemory) keepExpertsOnHost(raw *gguf.RawFileHandle, layers int) {
	if layers <= 0 {
		return
	}
	for layer := range min(layers, m.layers) {
		prefix := "blk." + strconv.Itoa(layer) + ".ffn_"
		for _, part := range [...]string{"gate", "up", "down"} {
			name := prefix + part + "_exps.weight"
			if tensor, ok := raw.Tensors[name]; ok {
				m.MetalWeights -= projectionBackingBytes(raw, name, tensor)
				m.HostExperts += int64(len(tensor.Data))
			}
		}
	}
	m.routedWeights = slices.DeleteFunc(m.routedWeights, func(bank routedDecodeWeights) bool { return bank.layer < layers })
}
