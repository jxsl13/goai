//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/expertcache"
)

const (
	// expertReaders is the number of concurrent reads. An Apple SSD reaches
	// its full rate from four reads of an expert matrix.
	expertReaders = 8
	// expertTileRows is the largest number of rows in one grouped product.
	expertTileRows = 32
)

// expertStream owns what the streamed layers of a model share. The recorder
// waits for the device before each layer, so that one set of buffers is enough.
type expertStream struct {
	model *gguf.RawFileHandle
	files *gguf.TensorReader
	slots int

	plan, values         unsafe.Pointer // see ExpertStreamBatch
	planBytes, valueSize int
	resident             unsafe.Pointer // set that keeps the banks wired, or nil

	hits, misses, bytes atomic.Uint64
	wait                atomic.Int64
}

// NewExpertStream reads the experts of model on demand and keeps up to slots
// experts of each layer in memory. Keep model open until the stream and its
// weights are closed.
func (Backend) NewExpertStream(model *gguf.RawFileHandle, slots int) (gpudecode.ExpertStream, error) {
	if !Available() {
		return nil, fmt.Errorf("metal: no GPU for streamed experts")
	}
	files, err := model.OpenTensorReader()
	if err != nil {
		return nil, fmt.Errorf("metal: open streamed experts: %w", err)
	}
	return &expertStream{model: model, files: files, slots: slots, resident: C.mtl_residency_new()}, nil
}

func (s *expertStream) Stats() gpudecode.ExpertStreamStats {
	return gpudecode.ExpertStreamStats{
		Hits: s.hits.Load(), Misses: s.misses.Load(), BytesRead: s.bytes.Load(),
		ReadWait: time.Duration(s.wait.Load()),
	}
}

func (s *expertStream) Close() error {
	C.mtl_residency_free(s.resident)
	s.resident = nil
	C.mtl_devbuf_free(s.plan)
	C.mtl_devbuf_free(s.values)
	s.plan, s.values, s.planBytes, s.valueSize = nil, nil, 0, 0
	return s.files.Close()
}

// streamedExperts is the bank of one layer. Its slots follow each other in
// three areas for the gate, up and down matrices.
type streamedExperts struct {
	stream   *expertStream
	geometry *residentMoE // without buffers
	cache    *expertcache.Cache
	bank     C.ExpertStreamBank
	memory   []byte // of the bank
	sizes    [3]int // bytes of one expert's matrices
	areas    [3]int
	source   [3]*io.SectionReader
}

func (s *expertStream) MapExperts(names [3]string) (gpudecode.Weight, error) {
	w := &streamedExperts{stream: s}
	var shapes [3][]int
	var types [3]uint32
	for i, name := range names {
		t, ok := s.model.Tensors[name]
		if !ok || len(t.Shape) != 3 {
			return nil, fmt.Errorf("metal: no expert bank %q", name)
		}
		shapes[i], types[i] = t.Shape, t.GGType
		var err error
		if w.source[i], err = s.files.Section(name); err != nil {
			return nil, err
		}
	}
	experts, hidden, dim := shapes[0][0], shapes[0][1], shapes[0][2]
	if types[0] != types[1] || [3]int(shapes[1]) != [3]int{experts, hidden, dim} ||
		[3]int(shapes[2]) != [3]int{experts, dim, hidden} {
		return nil, fmt.Errorf("metal: inconsistent expert banks for %q", names[0])
	}
	var err error
	w.geometry, w.sizes, err = newResidentMoE(dim, hidden, experts, types[0], types[2])
	if err != nil {
		return nil, err
	}
	if C.mtl_expert_stream_available(C.int(types[0]), C.int(types[2]), C.int(dim), C.int(hidden)) == 0 {
		return nil, fmt.Errorf("metal: no streamed experts for quant types %d and %d", types[0], types[2])
	}
	for i, source := range w.source {
		if source.Size() != int64(w.sizes[i]*experts) {
			return nil, fmt.Errorf("metal: invalid expert bank %q", names[i])
		}
	}
	slots := min(s.slots, experts)
	if w.cache, err = expertcache.New(experts, slots); err != nil {
		return nil, err
	}
	w.areas = [3]int{0, slots * w.sizes[0], slots * (w.sizes[0] + w.sizes[1])}
	total := slots * (w.sizes[0] + w.sizes[1] + w.sizes[2])
	bank := C.mtl_expert_weights_new(C.size_t(total), C.size_t(total), C.size_t(total))
	if bank == nil {
		return nil, fmt.Errorf("metal: could not allocate %d bytes for %d experts", total, slots)
	}
	C.mtl_residency_add(s.resident, bank)
	w.memory = unsafe.Slice((*byte)(C.mtl_buffer_contents(bank)), total)
	w.bank = C.ExpertStreamBank{weights: bank, up: C.size_t(w.areas[1]), down: C.size_t(w.areas[2]),
		dim: C.int(dim), hidden: C.int(hidden), gateType: C.int(types[0]), downType: C.int(types[2])}
	return w, nil
}

// GroupsExpertRows reports whether a single chunk already uses the
// grouped kernel, regardless of which experts are currently cached.
func (w *streamedExperts) GroupsExpertRows(rows, topK int) bool {
	return w.groups(rows, rows, topK)
}

func (w *streamedExperts) groups(count, rows, topK int) bool {
	g := w.geometry
	// A partial Q8 cache can require several grouped passes. Select the
	// same reduction on wide prompts even when every selection fits.
	// Preserve the resident path if the entire bank fits.
	if g.gateType == qtQ8_0 && g.downType == qtQ8_0 && w.cache.Slots() < g.experts && rows >= 32 && rows*topK >= 4*g.experts {
		return true
	}
	return C.mtl_expert_stream_groups(w.bank.gateType, w.bank.downType, w.bank.dim, w.bank.hidden,
		C.int(g.experts), C.int(topK), C.int(count), C.int(rows)) != 0
}

func (w *streamedExperts) Close() error {
	C.mtl_devbuf_free(w.bank.weights)
	w.bank.weights, w.memory = nil, nil
	return nil
}

// load reads experts into their slots.
func (w *streamedExperts) load(placements []expertcache.Placement) error {
	if len(placements) == 0 {
		return nil
	}
	var next atomic.Int64
	errs := make([]error, min(expertReaders, 3*len(placements)))
	var wg sync.WaitGroup
	for i := range errs {
		wg.Go(func() {
			for errs[i] == nil {
				n := int(next.Add(1)) - 1
				if n >= 3*len(placements) {
					return
				}
				p, part := placements[n/3], n%3
				size := w.sizes[part]
				at := w.areas[part] + p.Slot*size
				_, errs[i] = w.source[part].ReadAt(w.memory[at:at+size], int64(p.Expert*size))
			}
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("metal: read experts: %w", err)
	}
	w.stream.bytes.Add(uint64(len(placements) * (w.sizes[0] + w.sizes[1] + w.sizes[2])))
	return nil
}

// expertPlan gives the host's view of the shared plan buffer.
type expertPlan struct {
	routes, tokens, mapping []uint32
	tiles                   [][3]int32 // slot, first row, rows
	grids                   []uint32   // of the gate and down products
}

// reserve prepares the shared buffers for a batch.
func (s *expertStream) reserve(rows, topK, dim, hidden int) (C.ExpertStreamBatch, expertPlan, error) {
	n := rows * topK
	align := func(bytes int) int { return (bytes + 255) &^ 255 }
	area := align(4 * n)
	tiles := n/expertTileRows + 1 + s.slots
	tilesAt := 4 * area
	gridsAt := tilesAt + align(12*tiles)
	outputs := align(4 * n * hidden)
	var b C.ExpertStreamBatch
	if need := gridsAt + 24; need > s.planBytes {
		buffer := C.mtl_expert_weights_new(C.size_t(need), C.size_t(need), C.size_t(need))
		if buffer == nil {
			return b, expertPlan{}, fmt.Errorf("metal: could not allocate an expert plan of %d bytes", need)
		}
		C.mtl_devbuf_free(s.plan)
		s.plan, s.planBytes = buffer, need
	}
	if need := outputs + 4*n*dim; need > s.valueSize {
		buffer := C.mtl_expert_stream_values(C.size_t(need))
		if buffer == nil {
			return b, expertPlan{}, fmt.Errorf("metal: could not allocate %d bytes of expert outputs", need)
		}
		C.mtl_devbuf_free(s.values)
		s.values, s.valueSize = buffer, need
	}
	b = C.ExpertStreamBatch{
		plan: s.plan, factors: C.size_t(area), tokens: C.size_t(2 * area), mapping: C.size_t(3 * area),
		tiles: C.size_t(tilesAt), grids: C.size_t(gridsAt), values: s.values, outputs: C.size_t(outputs),
		rows: C.int(rows), topK: C.int(topK),
	}
	base := C.mtl_buffer_contents(s.plan)
	words := func(at, n int) []uint32 { return unsafe.Slice((*uint32)(unsafe.Add(base, at)), n) }
	return b, expertPlan{
		routes: words(0, n), tokens: words(2*area, n), mapping: words(3*area, n),
		tiles: unsafe.Slice((*[3]int32)(unsafe.Add(base, tilesAt)), tiles),
		grids: words(gridsAt, 6),
	}, nil
}

// group writes the grouped products of one pass. It places the outputs from
// position first on and returns the position after them.
func (p expertPlan) group(experts []expertcache.Placement, selections [][]int32, topK, first, dim, hidden int) int {
	tiles := 0
	for _, e := range experts {
		slots := selections[e.Expert]
		for i := 0; i < len(slots); i += expertTileRows {
			p.tiles[tiles] = [3]int32{int32(e.Slot), int32(first + i), int32(min(expertTileRows, len(slots)-i))}
			tiles++
		}
		for _, slot := range slots {
			p.tokens[first], p.mapping[slot] = uint32(int(slot)/topK), uint32(first)
			first++
		}
	}
	copy(p.grids, []uint32{uint32(hidden / 64), uint32(tiles), 1, uint32(dim / 64), uint32(tiles), 1})
	return first
}

// streamExperts records what [residentMoE] would, but only part of the experts
// is in memory. It waits for the router, reads the missing experts, and
// splits the batch into passes if they do not fit together.
func (m decodeRecorder) streamExperts(x, logits, residual, selectionBias gpudecode.Buffer, w *streamedExperts,
	rows, first, count, topK int, rawMode C.int, sigmoid bool, scale float32,
) (err error) {
	src, dst, bias, err := m.expertBuffers(x, logits, residual, selectionBias, w.geometry, rows, first, count, topK, rawMode, sigmoid)
	if err != nil {
		return err
	}
	g, s := w.geometry, w.stream
	if topK > w.cache.Slots() || w.memory == nil {
		return fmt.Errorf("metal: %d expert slots cannot serve %d experts per token", w.cache.Slots(), topK)
	}
	batch, plan, err := s.reserve(count, topK, g.dim, g.hidden)
	if err != nil {
		return err
	}
	batch.firstRow = C.int(first)
	if rc := C.mtl_recorder_expert_routes(m.r.handle, logits.(*DeviceBuffer).handle, C.size_t(4*first*g.experts), bias, &batch,
		C.int(g.experts), rawMode, boolToCInt(sigmoid), C.float(scale), m.r.takeBarrier()); rc != 0 {
		return fmt.Errorf("metal: expert routing failed (%d)", int(rc))
	}
	if err := m.FlushForHost(); err != nil {
		return err
	}
	passes, err := w.cache.Plan(plan.routes, count)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			w.cache.Reset()
		}
	}()
	if len(passes) > 1 || w.groups(count, rows, topK) {
		batch.grouped = 1
	}
	var selections [][]int32
	if batch.grouped != 0 {
		// A grouped batch can start on resident slots while the missing
		// experts load into disjoint slots. Preserve the plan's expert order
		// and leave multi-pass eviction schedules intact.
		if len(passes) == 1 && len(passes[0].Hits) > 0 && len(passes[0].Loads) > 0 {
			passes = []expertcache.Pass{{Hits: passes[0].Hits}, {Loads: passes[0].Loads}}
		}
		selections = make([][]int32, g.experts)
		for i, expert := range plan.routes {
			selections[expert] = append(selections[expert], int32(i))
		}
	}

	start := time.Now()
	if err := w.load(passes[0].Loads); err != nil {
		return err
	}
	s.wait.Add(int64(time.Since(start)))
	position := 0
	for i, pass := range passes {
		s.hits.Add(uint64(len(pass.Hits)))
		s.misses.Add(uint64(len(pass.Loads)))
		experts := append(pass.Hits, pass.Loads...)
		if batch.grouped != 0 {
			position = plan.group(experts, selections, topK, position, g.dim, g.hidden)
		} else {
			slots := make([]uint32, g.experts)
			for _, e := range experts {
				slots[e.Expert] = uint32(e.Slot)
			}
			for j, expert := range plan.routes {
				plan.routes[j] = slots[expert]
			}
		}
		if rc := C.mtl_recorder_expert_pass(m.r.handle, src, &batch, &w.bank); rc != 0 {
			return fmt.Errorf("metal: expert pass failed (%d)", int(rc))
		}
		if i+1 == len(passes) {
			break
		}
		// Read the next group while the device works on this one.
		loaded := make(chan error, 1)
		go func() { loaded <- w.load(passes[i+1].Loads) }()
		flushErr := m.FlushForHost()
		start := time.Now()
		if err := errors.Join(flushErr, <-loaded); err != nil {
			return err
		}
		s.wait.Add(int64(time.Since(start)))
	}
	if rc := C.mtl_recorder_expert_sum(m.r.handle, dst, &batch, C.int(g.dim)); rc != 0 {
		return fmt.Errorf("metal: expert sum failed (%d)", int(rc))
	}
	runtime.KeepAlive([]gpudecode.Buffer{x, logits, residual, selectionBias})
	runtime.KeepAlive(w)
	return nil
}

// expertBuffers checks the buffers of an expert batch and returns the handles
// of the input, the residual and the optional selection bias.
func (m decodeRecorder) expertBuffers(x, logits, residual, selectionBias gpudecode.Buffer, w *residentMoE,
	rows, first, count, topK int, rawMode C.int, sigmoid bool,
) (src, dst, bias unsafe.Pointer, err error) {
	in, inOK := x.(*DeviceBuffer)
	gate, gateOK := logits.(*DeviceBuffer)
	out, outOK := residual.(*DeviceBuffer)
	if m.r == nil || m.r.handle == nil || !inOK || !gateOK || !outOK || in == nil || gate == nil || out == nil ||
		in.handle == nil || gate.handle == nil || out.handle == nil || in.bytes != 4 || gate.bytes != 4 || out.bytes != 4 ||
		rows <= 0 || first < 0 || count <= 0 || first > rows-count || topK < 1 || topK > w.experts ||
		rows > in.n/w.dim || rows > gate.n/w.experts || rows > out.n/w.dim ||
		rows > math.MaxInt32/topK/max(w.dim, 2*w.hidden) {
		return nil, nil, nil, fmt.Errorf("metal: invalid resident MoE shape or buffers")
	}
	if selectionBias != nil {
		b, ok := selectionBias.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || b.n < w.experts || rawMode == 1 {
			return nil, nil, nil, fmt.Errorf("metal: invalid expert selection bias")
		}
		return in.handle, out.handle, b.handle, nil
	}
	if sigmoid {
		return nil, nil, nil, fmt.Errorf("metal: sigmoid expert routing requires a selection bias")
	}
	return in.handle, out.handle, nil, nil
}
