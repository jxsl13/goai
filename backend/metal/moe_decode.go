//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/mlxbank"
)

//go:embed kernels/moe_decode.metal
var residentMoESource string

func init() {
	if Available() {
		C.mtl_set_resident_moe_source((*C.char)(unsafe.Pointer(unsafe.StringData(residentMoESource))), C.size_t(len(residentMoESource)))
	}
}

type residentMoE struct {
	handles              [3]unsafe.Pointer
	offsets              [3]C.size_t
	owned                []unsafe.Pointer
	model                *gguf.RawFileHandle
	dim, hidden, experts int
	gateType, downType   uint32
}

// ShortPromptSampleRows gives the short-prompt row budget for which
// this expert bank benefits from including the sampling row in prefill.
func (w *residentMoE) ShortPromptSampleRows() int {
	if w.dim == 2048 && w.hidden == 512 && w.experts == 256 && w.gateType == uint32(gguf.Q4_K) &&
		(w.downType == uint32(gguf.Q5_K) || w.downType == uint32(gguf.Q6_K)) && DeviceName() == "Apple M2 Pro" {
		return 12
	}
	return 0
}

func (w *residentMoE) Close() error {
	for _, handle := range w.owned {
		C.mtl_devbuf_free(handle)
	}
	w.owned = nil
	w.handles = [3]unsafe.Pointer{}
	w.model = nil
	return nil
}

func newResidentMoE(dim, hidden, experts int, gateType, downType uint32) (*residentMoE, [3]int, error) {
	var sizes [3]int
	if dim <= 0 || hidden <= 0 ||
		dim > math.MaxInt32/hidden || experts < 1 || experts > math.MaxInt32 {
		return nil, sizes, fmt.Errorf("metal: invalid MoE weight geometry")
	}
	layout := func(qt uint32, cols int) int {
		switch gguf.QuantType(qt) {
		case gguf.Q3_K, gguf.Q4_K, gguf.Q5_K, gguf.Q6_K, gguf.Q8_0, gguf.Q5_0, gguf.Q4_0, gguf.MXFP4, gguf.MLX4:
			rowBytes, align, _ := residentRowBytes(qt, cols)
			if cols%align == 0 {
				return rowBytes
			}
		}
		return 0
	}
	gate, down := layout(gateType, dim), layout(downType, hidden)
	if gate == 0 || down == 0 || C.mtl_resident_moe_available(C.int(gateType), C.int(downType), C.int(hidden)) == 0 {
		return nil, sizes, fmt.Errorf("metal: indexed MoE unavailable for quant types %d and %d", gateType, downType)
	}
	sizes = [3]int{hidden * gate, hidden * gate, dim * down}
	if experts > math.MaxInt/(sizes[0]+sizes[1]+sizes[2]) {
		return nil, sizes, fmt.Errorf("metal: MoE weight banks exceed addressable memory")
	}
	return &residentMoE{dim: dim, hidden: hidden, experts: experts, gateType: gateType, downType: downType}, sizes, nil
}

// UploadDecodeMoEExperts uploads a packed bank used by sparse quantized decode.
func (Backend) UploadDecodeMoEExperts(experts []gpudecode.MoEExpert, dim, hidden int,
	gateType, downType uint32,
) (gpudecode.Weight, error) {
	weights, sizes, err := newResidentMoE(dim, hidden, len(experts), gateType, downType)
	if err != nil {
		return nil, err
	}
	for i, expert := range experts {
		if len(expert.Gate) != sizes[0] || len(expert.Up) != sizes[1] || len(expert.Down) != sizes[2] {
			return nil, fmt.Errorf("metal: invalid MoE weights for expert %d", i)
		}
	}
	total := len(experts) * (sizes[0] + sizes[1] + sizes[2])
	handle := C.mtl_expert_weights_new(C.size_t(total), C.size_t(total), C.size_t(total))
	if handle == nil {
		return nil, fmt.Errorf("metal: MoE bank allocation failed (%d bytes)", total)
	}
	weights.owned = []unsafe.Pointer{handle}
	for part := range weights.handles {
		weights.handles[part] = handle
	}
	weights.offsets[1] = C.size_t(len(experts) * sizes[0])
	weights.offsets[2] = C.size_t(len(experts) * (sizes[0] + sizes[1]))
	for i, expert := range experts {
		for part, data := range [...][]byte{expert.Gate, expert.Up, expert.Down} {
			C.mtl_expert_weights_set(handle, weights.offsets[part]+C.size_t(i*sizes[part]), unsafe.Pointer(&data[0]), C.size_t(len(data)))
		}
	}
	return weights, nil
}

// MapDecodeMoEExperts uses GGUF expert banks in gate, up, down order.
// Banks with complete file pages are mapped. Others are copied into Metal
// storage. Aligned MLX4 banks share their original allocation. Keep model
// open and its bytes immutable until the weight and its recorded work are released.
func (Backend) MapDecodeMoEExperts(model *gguf.RawFileHandle, names [3]string) (gpudecode.Weight, error) {
	return mapResidentMoEBanks(model, names, false)
}

// MapDecodeSquaredReLUExperts maps the up and down expert banks for a
// squared-ReLU feed-forward block. The checkpoint must outlive the weights.
func (Backend) MapDecodeSquaredReLUExperts(model *gguf.RawFileHandle, up, down string) (gpudecode.Weight, error) {
	return mapResidentMoEBanks(model, [3]string{"", up, down}, true)
}

func mapResidentMoEBanks(model *gguf.RawFileHandle, names [3]string, squared bool) (gpudecode.Weight, error) {
	if model == nil || model.RawFile == nil {
		return nil, fmt.Errorf("metal: no mapped MoE model")
	}
	gate, up, down := model.Tensors[names[0]], model.Tensors[names[1]], model.Tensors[names[2]]
	if len(up.Shape) != 3 {
		return nil, fmt.Errorf("metal: invalid mapped up expert bank")
	}
	if squared {
		if up.GGType != qtQ4_0 || down.GGType != qtQ4_0 {
			return nil, fmt.Errorf("metal: squared-ReLU experts require Q4_0 banks")
		}
		gate = up // same geometry; no separate gate allocation is needed
	} else if !slices.Equal(up.Shape, gate.Shape) || up.GGType != gate.GGType {
		return nil, fmt.Errorf("metal: inconsistent mapped gate and up expert banks")
	}
	experts, hidden, dim := gate.Shape[0], gate.Shape[1], gate.Shape[2]
	if !slices.Equal(down.Shape, []int{experts, dim, hidden}) {
		return nil, fmt.Errorf("metal: inconsistent mapped down expert bank")
	}
	weights, sizes, err := newResidentMoE(dim, hidden, experts, gate.GGType, down.GGType)
	if err != nil {
		return nil, err
	}
	for i, w := range [...]gguf.QuantTensor{gate, up, down} {
		if squared && i == 0 {
			continue
		}
		if len(w.Data) != sizes[i]*experts {
			_ = weights.Close()
			return nil, fmt.Errorf("metal: invalid expert bank %s", names[i])
		}
		pages, offset, ok := model.MappedTensorPages(names[i])
		var handle unsafe.Pointer
		if w.GGType == qtMLX4 && mlxbank.Shareable(w.Data) {
			handle = shareMLX4Bank(w.Data)
			if handle == nil {
				// The planner counted these host pages once. A second bank
				// could exceed the fitted working set.
				_ = weights.Close()
				return nil, fmt.Errorf("metal: could not share expert bank %s", names[i])
			}
			offset = 0
		} else if ok {
			handle = C.mtl_map_weight_pages(unsafe.Pointer(&pages[0]), C.size_t(len(pages)))
		}
		if handle == nil {
			// Metal requires complete mapped pages. A tensor can end at a
			// partial file page, so copy just that bank in this case.
			offset = 0
			size := C.size_t(len(w.Data))
			handle = C.mtl_expert_weights_new(size, size, size)
			if handle == nil {
				_ = weights.Close()
				return nil, fmt.Errorf("metal: could not allocate expert bank %s", names[i])
			}
			C.mtl_expert_weights_set(handle, 0, unsafe.Pointer(&w.Data[0]), size)
		}
		weights.handles[i], weights.offsets[i] = handle, C.size_t(offset)
		weights.owned = append(weights.owned, handle)
	}
	weights.model = model
	return weights, nil
}

// SetGroupedExpertPrefill permits smaller grouped products for a qualified Qwen prompt.
func (m decodeRecorder) SetGroupedExpertPrefill(enabled bool) { m.r.groupedExpertPrefill = enabled }

// SetGroupedExpertsOnly shares expert reads without changing the dense projections.
func (m decodeRecorder) SetGroupedExpertsOnly(enabled bool) { m.r.groupedExpertsOnly = enabled }

func (m decodeRecorder) MoEAdd(x, logits, residual, selectionBias gpudecode.Buffer, weights gpudecode.Weight,
	rows, topK int, raw, sigmoid bool, scale float32,
) error {
	return m.moeAdd(x, logits, residual, selectionBias, weights, rows, 0, rows, topK, boolToCInt(raw), sigmoid, scale, [3]gpudecode.Buffer{}, false)
}

// MoEAddSelected computes the requested residual rows in prompt order.
// Unselected rows are dead. Keep nearby rows together to avoid dispatching
// a full set of expert kernels for each short prompt.
func (m decodeRecorder) MoEAddSelected(x, logits, residual, selectionBias gpudecode.Buffer, weights gpudecode.Weight,
	rows int, selected []int, topK int, raw, sigmoid bool, scale float32,
) error {
	previous := -1
	for _, row := range selected {
		if row <= previous || row >= rows {
			return fmt.Errorf("metal: expected increasing expert rows within batch of %d", rows)
		}
		previous = row
	}
	const tileRows = 32
	for len(selected) > 0 {
		first, last := selected[0], selected[0]
		selected = selected[1:]
		for len(selected) > 0 && selected[0]-last <= tileRows {
			last, selected = selected[0], selected[1:]
		}
		if err := m.moeAdd(x, logits, residual, selectionBias, weights, rows, first, last-first+1, topK,
			boolToCInt(raw), sigmoid, scale, [3]gpudecode.Buffer{}, false); err != nil {
			return err
		}
		if len(selected) > 0 {
			// The next range reuses the recorder's routing scratch.
			if err := m.Barrier(); err != nil {
				return err
			}
		}
	}
	return nil
}

// MoEAddBiasedMXFP4 projects selected experts with their learned biases
// and GPT-OSS's clamped gate activation before combining the residual.
func (m decodeRecorder) MoEAddBiasedMXFP4(x, logits, residual, gateBias, upBias, downBias gpudecode.Buffer,
	weights gpudecode.Weight, rows, topK int, scale float32,
) error {
	if gateBias == nil || upBias == nil || downBias == nil {
		return fmt.Errorf("metal: GPT-OSS experts require all three bias buffers")
	}
	return m.moeAdd(x, logits, residual, nil, weights, rows, 0, rows, topK, 0, false, scale,
		[3]gpudecode.Buffer{gateBias, upBias, downBias}, false)
}

// MoEAddSquaredReLU routes selected Q4_0 experts using sigmoid affinities and
// accumulates their squared-ReLU projections into the residual.
func (m decodeRecorder) MoEAddSquaredReLU(x, logits, residual, selectionBias gpudecode.Buffer,
	weights gpudecode.Weight, rows, topK int, normalize bool, scale float32) error {
	if selectionBias == nil {
		return fmt.Errorf("metal: squared-ReLU experts require a selection bias")
	}
	var rawMode C.int
	if !normalize {
		rawMode = 2
	}
	return m.moeAdd(x, logits, residual, selectionBias, weights, rows, 0, rows, topK, rawMode, true, scale, [3]gpudecode.Buffer{}, true)
}

func (m decodeRecorder) moeAdd(x, logits, residual, selectionBias gpudecode.Buffer, weights gpudecode.Weight,
	rows, first, count, topK int, rawMode C.int, sigmoid bool, scale float32, expertBias [3]gpudecode.Buffer, squared bool,
) error {
	if streamed, ok := weights.(*streamedExperts); ok && streamed != nil {
		if squared || expertBias[0] != nil {
			return fmt.Errorf("metal: streamed experts support only SwiGLU without projection bias")
		}
		return m.streamExperts(x, logits, residual, selectionBias, streamed, rows, first, count, topK, rawMode, sigmoid, scale)
	}
	w, ok := weights.(*residentMoE)
	if !ok || w == nil || w.handles[1] == nil || w.handles[2] == nil ||
		(squared && (w.gateType != qtQ4_0 || w.downType != qtQ4_0)) || (!squared && w.handles[0] == nil) {
		return fmt.Errorf("metal: invalid resident MoE weights")
	}
	src, dst, biasHandle, err := m.expertBuffers(x, logits, residual, selectionBias, w, rows, first, count, topK, rawMode, sigmoid)
	if err != nil {
		return err
	}
	var biases [3]unsafe.Pointer
	if expertBias[0] != nil {
		if w.gateType != qtMXFP4 || w.downType != qtMXFP4 {
			return fmt.Errorf("metal: expert projection bias requires MXFP4 weights")
		}
		for i, width := range [...]int{w.hidden, w.hidden, w.dim} {
			b, ok := expertBias[i].(*DeviceBuffer)
			if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n/w.experts < width {
				return fmt.Errorf("metal: invalid MXFP4 projection bias %d", i)
			}
			biases[i] = b.handle
		}
	}
	rc := C.mtl_recorder_moe_add(m.r.handle, src, logits.(*DeviceBuffer).handle, dst, biasHandle,
		w.handles[0], w.offsets[0], w.handles[1], w.offsets[1], w.handles[2], w.offsets[2],
		biases[0], biases[1], biases[2], C.int(rows), C.int(first), C.int(count), C.int(w.dim), C.int(w.hidden), C.int(w.experts), C.int(topK), C.int(w.gateType), C.int(w.downType),
		rawMode, boolToCInt(sigmoid), C.float(scale), boolToCInt(squared), boolToCInt(m.r.groupedExpertPrefill || m.r.groupedExpertsOnly), m.r.takeBarrier())
	runtime.KeepAlive([]gpudecode.Buffer{x, logits, residual, selectionBias})
	runtime.KeepAlive(expertBias)
	runtime.KeepAlive(w)
	if rc != 0 {
		return fmt.Errorf("metal: resident MoE recording failed (%d)", int(rc))
	}
	return nil
}

func (m decodeRecorder) RowAxpy(dst, src, weights gpudecode.Buffer, rows, cols int) error {
	if m.r == nil || m.r.handle == nil || rows < 1 || cols < 1 || rows > math.MaxInt32/cols {
		return fmt.Errorf("metal: invalid shared expert residual shape")
	}
	buffers := [...]gpudecode.Buffer{dst, src, weights}
	sizes := [...]int{rows * cols, rows * cols, rows}
	var handles [len(buffers)]unsafe.Pointer
	for i, buffer := range buffers {
		b, ok := buffer.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] {
			return fmt.Errorf("metal: shared expert residual requires live float32 buffers")
		}
		handles[i] = b.handle
	}
	rc := C.mtl_recorder_moe_row_axpy(m.r.handle, handles[0], handles[1], handles[2],
		C.int(rows), C.int(cols), m.r.takeBarrier())
	runtime.KeepAlive(buffers)
	if rc != 0 {
		return fmt.Errorf("metal: shared expert residual failed (%d)", int(rc))
	}
	return nil
}

// SharedExpertAdd projects the gate, applies sigmoid and adds the weighted update.
func (m decodeRecorder) SharedExpertAdd(input, gate, update, residual gpudecode.Buffer, rows, width int) (bool, error) {
	// At 32 rows the regular gate already uses the matrix-unit path.
	if rows < 1 || rows >= 32 || width != 2048 {
		return false, nil
	}
	if m.r == nil || m.r.handle == nil {
		return false, fmt.Errorf("metal: missing shared expert recorder")
	}
	buffers := [...]gpudecode.Buffer{input, gate, update, residual}
	sizes := [...]int{rows * width, width, rows * width, rows * width}
	var handles [len(buffers)]unsafe.Pointer
	for i, buf := range buffers {
		b, ok := buf.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] {
			return false, fmt.Errorf("metal: invalid shared expert buffers")
		}
		handles[i] = b.handle
	}
	if handles[3] == handles[1] {
		return false, fmt.Errorf("metal: shared expert residual aliases gate weights")
	}
	used := C.mtl_record_shared_expert(m.r.handle, handles[0], handles[1], handles[2], handles[3], C.int(rows)) != 0
	runtime.KeepAlive(buffers)
	if used {
		m.r.takeBarrier()
	}
	return used, nil
}

// MLX4SharedMoE records one normalized 8-of-256 row with a gated shared expert.
func (m decodeRecorder) MLX4SharedMoE(x, logits, residual, scalar gpudecode.Buffer,
	bank, gate, up, down gpudecode.Weight) (bool, error) {
	w, ok := bank.(*residentMoE)
	if !ok || w == nil || w.gateType != qtMLX4 || w.downType != qtMLX4 || w.experts != 256 ||
		w.dim != 2048 || w.hidden != 512 || w.offsets != [3]C.size_t{} {
		return false, nil
	}
	shared := [3]gpudecode.Weight{gate, up, down}
	var handles [3]unsafe.Pointer
	for i, weight := range shared {
		q, ok := weight.(*ResidentQWeight)
		n, k := w.hidden, w.dim
		if i == 2 {
			n, k = k, n
		}
		if !ok || q == nil || q.qt != qtMLX4 || q.offset != 0 || q.n != n || q.k != k ||
			q.handle == nil || w.handles[i] == nil {
			return false, nil
		}
		handles[i] = q.handle
	}
	src, dst, _, err := m.expertBuffers(x, logits, residual, nil, w, 1, 0, 1, 8, 0, false)
	if err != nil {
		return false, err
	}
	scale, ok := scalar.(*DeviceBuffer)
	if !ok || scale == nil || scale.handle == nil || scale.bytes != 4 || scale.n < w.dim || scale.handle == dst {
		return false, fmt.Errorf("metal: invalid MLX4 shared expert gate")
	}
	barrier := m.r.takeBarrier()
	rc := C.mtl_record_mlx4_shared_moe(m.r.handle, src, logits.(*DeviceBuffer).handle, dst,
		w.handles[0], w.handles[1], w.handles[2], handles[0], handles[1], handles[2], scale.handle, barrier)
	runtime.KeepAlive(w)
	runtime.KeepAlive(shared)
	runtime.KeepAlive(x)
	runtime.KeepAlive(logits)
	runtime.KeepAlive(residual)
	runtime.KeepAlive(scalar)
	if rc == 1 {
		m.r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: MLX4 shared MoE recording failed (%d)", rc)
	}
	return true, nil
}

func (w *residentMoE) GroupsMLX4Prompt(rows int) bool {
	return w.gateType == qtMLX4 && w.downType == qtMLX4 && w.dim == 2048 && w.hidden == 512 &&
		w.experts == 256 && C.mtl_mlx4_prompt_groups(C.int(rows)) != 0
}

func (w *residentMoE) SupportsPackedRouter() bool {
	return w.dim == 2048 && w.experts == 256 && w.gateType == qtMLX4 && DeviceName() == "Apple M2 Pro"
}

func (m decodeRecorder) PackedRouter(x, weights, out gpudecode.Buffer) (bool, error) {
	if m.r == nil || m.r.handle == nil {
		return false, fmt.Errorf("metal: invalid router recorder")
	}
	buffers := [...]gpudecode.Buffer{x, weights, out}
	sizes := [...]int{2048, 256 * (2048 / 64) * 18, 256}
	var handles [3]unsafe.Pointer
	for i, v := range buffers {
		b, ok := v.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < sizes[i] || slices.Contains(handles[:i], b.handle) {
			return false, fmt.Errorf("metal: invalid packed router buffers")
		}
		handles[i] = b.handle
	}
	rc := C.mtl_record_packed_router(m.r.handle, handles[0], handles[1], handles[2], boolToCInt(m.r.pendingBarrier))
	runtime.KeepAlive(buffers)
	if rc == 1 {
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: packed router recording failed (%d)", rc)
	}
	m.r.takeBarrier()
	return true, nil
}
