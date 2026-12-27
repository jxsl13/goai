package gpu

import (
	"fmt"
	"math"
	"strconv"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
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

// UnifiedBudget accounts for both the available host RAM and the Metal
// working set. Shared MLX4 banks already occupy host RAM when the server
// probes the machine. They still count toward the Metal working set.
// Both limits are in bytes.
func (m ModelMemory) UnifiedBudget(host, metal int64) int64 {
	host, metal = max(0, host), max(0, metal)
	host += min(m.routed.shared, math.MaxInt64-host)
	return min(host, metal+min(max(0, m.HostExpertBytes), math.MaxInt64-metal))
}

type hostExperts struct {
	ctx   *backend.Context
	input []float32
}

func (d *Decoder) recordHostExperts(r recorder, moe *nlp.QuantMoE, in buffer, rows int) error {
	y, err := d.hostForward(r, in, rows, moe.Forward)
	if err != nil {
		return err
	}
	if err := d.mo.b.UploadF32(y); err != nil {
		return err
	}
	if err := d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d); err != nil {
		return err
	}
	return recordBarrier(r)
}

// hostForward completes the recorded commands, reads rows×d of in and
// returns forward's result for them as rows×d host floats.
func (d *Decoder) hostForward(r recorder, in buffer, rows int, forward func(*backend.Context, *tensor.Tensor) (*tensor.Tensor, error)) ([]float32, error) {
	// A host layer consumes the current command buffer immediately.
	// No subsequent token may be staged before its input is known.
	split, ok := r.(interface{ FlushForHost() error })
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: recorder cannot synchronize host layers")
	}
	if err := split.FlushForHost(); err != nil {
		return nil, err
	}
	h := d.hostExperts
	n := rows * d.d
	if cap(h.input) < n {
		h.input = make([]float32, n)
	}
	x := h.input[:n]
	if err := in.DownloadF32(x); err != nil {
		return nil, err
	}
	y, err := forward(h.ctx, tensor.WrapFloat32(tensor.Shape{rows, d.d}, x))
	if err != nil {
		return nil, err
	}
	y = y.Contiguous()
	return y.Storage().F32()[y.Offset():][:n], nil
}

// WithMetalCPUFFN keeps the SwiGLU feed-forward weights of the listed
// zero-based dense blocks on the CPU, as llama.cpp's --n-cpu-ffn does.
// Attention and the remaining blocks stay on Metal. Each listed block
// waits for the CPU, so decoding slows down in exchange for Metal memory.
// Mixture-of-experts models use [WithMetalCPUExperts] instead. Import
// backend/cpu for host kernels.
func WithMetalCPUFFN(layers []int) MetalBatchOption {
	selected := make(map[int]bool, len(layers))
	for _, i := range layers {
		selected[i] = true
	}
	return func(cfg *metalBatchConfig) { cfg.cpuFFN = selected }
}

// placeCPUFFN moves the dense feed-forward bytes of the listed blocks
// from the Metal weights to the host side of the plan.
func (m *ModelMemory) placeCPUFFN(raw *gguf.RawFileHandle, layers map[int]bool) error {
	for i := range layers {
		if i < 0 || i >= m.layers {
			return fmt.Errorf("nlp/gpu: CPU FFN block %d outside model depth %d", i, m.layers)
		}
		prefix := "blk." + strconv.Itoa(i) + ".ffn_"
		if _, ok := raw.Tensors[prefix+"gate_exps.weight"]; ok {
			return fmt.Errorf("nlp/gpu: block %d holds experts; place MoE experts on the CPU instead of a dense FFN", i)
		}
		for _, suffix := range []string{"gate.weight", "up.weight", "down.weight"} {
			name := prefix + suffix
			t, ok := raw.Tensors[name]
			if !ok {
				return fmt.Errorf("nlp/gpu: CPU FFN needs gated tensor %s", name)
			}
			m.HostExpertBytes += int64(len(t.Data))
			m.MetalWeights -= projectionBackingBytes(raw, name, t)
		}
	}
	return nil
}

// hostSwiGLU gives the decoder its own views of a block's encoded
// feed-forward matrices, so closing the loader's model leaves them usable.
func hostSwiGLU(f *nn.QuantSwiGLU) *nn.QuantSwiGLU {
	view := func(l *nn.QuantLinear) *nn.QuantLinear {
		return &nn.QuantLinear{Weight: l.Weight, QT: l.QT, In: l.In, Out: l.Out}
	}
	return &nn.QuantSwiGLU{Gate: view(f.Gate), Up: view(f.Up), Down: view(f.Down)}
}

// enableHostFFN checks that every host block is a plain gated FFN and
// prepares the CPU context. The pre-encoded next step cannot pause for
// the CPU, so encode overlap is switched off.
func (d *Decoder) enableHostFFN(layers map[int]bool) error {
	if len(layers) == 0 {
		return nil
	}
	if d.ffnGELU || d.ffnReLU2 || d.ffnGEGLU || d.ffnGeGLUTanh || d.postNorm || d.sandwich {
		return fmt.Errorf("nlp/gpu: CPU FFN supports SwiGLU blocks with a pre-FFN norm only")
	}
	for i := range layers {
		if i < 0 || i >= len(d.blocks) {
			return fmt.Errorf("nlp/gpu: CPU FFN block %d outside model depth %d", i, len(d.blocks))
		}
		if d.blocks[i].hostFFN == nil {
			return fmt.Errorf("nlp/gpu: block %d has no dense FFN to place on the CPU", i)
		}
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		return fmt.Errorf("nlp/gpu: CPU backend required for host FFN")
	}
	if d.hostExperts == nil {
		d.hostExperts = &hostExperts{ctx: backend.NewContext().WithBackend(cpu)}
	}
	d.ops.asyncEncode = false
	return nil
}

// recordHostFFN runs one block's feed-forward on the CPU and adds it to
// the residual on the device, after the commands recorded so far finish.
func (d *Decoder) recordHostFFN(r recorder, b block, in buffer, rows int) error {
	y, err := d.hostForward(r, in, rows, func(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
		return b.hostFFN.Forward(ctx, x)
	})
	if err != nil {
		return err
	}
	if err := d.mo.b.UploadF32(y); err != nil {
		return err
	}
	if b.gFFN2 != nil {
		if err := firstErr(d.norm(r, d.mo.b, b.gFFN2, nil, d.mo.b, rows), recordBarrier(r)); err != nil {
			return err
		}
	}
	if d.residualWeights != nil {
		axpy, ok := r.(rowAxpyRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): recorder cannot apply the residual multiplier", d.ops.name)
		}
		return firstErr(axpy.RowAxpy(d.dx.b, d.mo.b, d.residualWeights.b, rows, d.d), recordBarrier(r))
	}
	return firstErr(d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d), recordBarrier(r))
}
