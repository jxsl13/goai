package gpu

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/tensor"
)

type metalBatchAttention interface {
	RecordBatchedAttentionF16KV(q, k, v, inv, kc, vc, out buffer, states []uint32,
		heads, kvHeads, dk, qStride, kvStride, kOff, vOff int, posDiv, scale float32, interleaved bool) error
}

// batchedMetalDecoder consumes one token per active sequence using shared
// resident weights and independent binary16 KV state. It serializes calls;
// supply several active sequences in the same call to share projections.
type batchedMetalDecoder struct {
	mu     sync.Mutex
	model  *Decoder
	slots  []*metalBatchSequence
	active []*metalBatchSequence
	seen   []bool
	tokens []int
	states []uint32
}

var _ gpudecode.BatchedLlama = (*batchedMetalDecoder)(nil)

// NewBatchedQuantMetalFromGGUF serves dense Llama sequences from a single set
// of mapped Metal weights. Keep raw open until Close. Reserve one KV slot per
// maxSequences in [1,512], with capacity contextLimit per slot; zero uses the
// checkpoint's context size. NewSequence returns nil when every slot is live.
func NewBatchedQuantMetalFromGGUF(raw *gguf.RawFileHandle, maxSequences, contextLimit int) (gpudecode.BatchedLlama, error) {
	if maxSequences < 1 || maxSequences > 512 {
		return nil, fmt.Errorf("nlp/gpu: Metal sequence capacity %d outside [1,512]", maxSequences)
	}
	d, err := newQuantMetalFromGGUF(raw, contextLimit, maxSequences)
	if err != nil {
		return nil, err
	}
	if d.kvStorage != kvF16 || !concurrentMetalDecodeEligible(d) || d.v > math.MaxInt32/maxSequences {
		d.Release()
		return nil, fmt.Errorf("nlp/gpu: incompatible Llama geometry for batched Metal")
	}
	return &batchedMetalDecoder{model: d, slots: make([]*metalBatchSequence, maxSequences),
		active: make([]*metalBatchSequence, maxSequences), seen: make([]bool, maxSequences),
		tokens: make([]int, maxSequences), states: make([]uint32, 2*maxSequences)}, nil
}

type metalBatchSequence struct {
	decoder *batchedMetalDecoder
	slot    int
	length  int
}

func (s *metalBatchSequence) Len() int {
	s.decoder.mu.Lock()
	defer s.decoder.mu.Unlock()
	return s.length
}
func (s *metalBatchSequence) Release() {
	d := s.decoder
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.slots[s.slot] == s {
		d.slots[s.slot] = nil
	}
}

func (b *batchedMetalDecoder) NewSequence() gpudecode.BatchSequence {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil {
		return nil
	}
	for i, current := range b.slots {
		if current == nil {
			seq := &metalBatchSequence{decoder: b, slot: i}
			b.slots[i] = seq
			return seq
		}
	}
	return nil
}

func (b *batchedMetalDecoder) Ctx() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil {
		return 0
	}
	return b.model.Ctx()
}

func (b *batchedMetalDecoder) Close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model != nil {
		b.model.Release()
		b.model = nil
		clear(b.slots)
		clear(b.active)
	}
}

// Logits advances each listed sequence and returns independent caller-owned
// rows in the same order as active.
func (b *batchedMetalDecoder) Logits(active []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.prepare(active, tokens); err != nil {
		return nil, err
	}
	width := b.model.v
	logits, err := b.model.ops.scratchBuffer(len(active) * width)
	if err != nil {
		return nil, err
	}
	if err := b.forward(len(active), logits); err != nil {
		logits.Release()
		return nil, err
	}
	b.advance(len(active))
	return &metalBatchLogits{buf: logits, rows: len(active), cols: width}, nil
}

// Decode advances each listed sequence and returns the argmax of each row.
func (b *batchedMetalDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.prepare(active, tokens); err != nil {
		return nil, err
	}
	d, rows := b.model, len(active)
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
	if err != nil {
		return nil, err
	}
	if err := b.forward(rows, logits); err != nil {
		return nil, err
	}
	result := make([]int32, rows)
	if argmax, ok := logits.(deviceArgmaxRows); ok {
		if err := argmax.ArgmaxRowsInto(d.v, result); err != nil {
			return nil, err
		}
	} else {
		host := make([]float32, rows*d.v)
		if err := logits.DownloadF32(host); err != nil {
			return nil, err
		}
		for row := range result {
			result[row] = int32(sampling.Argmax(host[row*d.v : (row+1)*d.v]))
		}
	}
	b.advance(rows)
	return result, nil
}

func (b *batchedMetalDecoder) prepare(active []gpudecode.BatchSequence, tokens []int32) error {
	d := b.model
	if d == nil {
		return fmt.Errorf("nlp/gpu: Metal batch decoder is closed")
	}
	if len(active) != len(tokens) || len(active) == 0 || len(active) > len(b.slots) {
		return fmt.Errorf("nlp/gpu: invalid Metal batch of %d sequences and %d tokens", len(active), len(tokens))
	}
	clear(b.seen)
	for row, handle := range active {
		s, ok := handle.(*metalBatchSequence)
		if !ok || s == nil || s.decoder != b || b.slots[s.slot] != s || b.seen[s.slot] {
			return fmt.Errorf("nlp/gpu: invalid or repeated Metal sequence at row %d", row)
		}
		if tokens[row] < 0 || int(tokens[row]) >= d.v || s.length >= d.maxLen {
			return fmt.Errorf("nlp/gpu: Metal batch row %d outside token or position limits", row)
		}
		b.seen[s.slot] = true
		b.active[row], b.tokens[row] = s, int(tokens[row])
		b.states[2*row], b.states[2*row+1] = uint32(s.slot*d.maxLen*d.kvDim), uint32(s.length)
	}
	return nil
}

func (b *batchedMetalDecoder) advance(rows int) {
	for _, seq := range b.active[:rows] {
		seq.length++
	}
}

func (b *batchedMetalDecoder) forward(rows int, logits buffer) error {
	d := b.model
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	host := d.batchEmbedHost(rows)
	if err := d.gatherEmbeddings(host, b.tokens[:rows]); err != nil {
		return err
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return err
	}
	acquire := d.ops.newDecodeRecorder
	if acquire == nil {
		acquire = d.ops.newRecorder
	}
	r, err := acquire()
	if err != nil {
		return err
	}
	defer r.Free()
	attention, ok := r.(metalBatchAttention)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks batched binary16 attention")
	}
	for _, layer := range d.blocks {
		if err := b.recordLayer(r, attention, layer, rows); err != nil {
			return err
		}
	}
	if err := d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if err := d.recordLogits(r, logits, rows); err != nil {
		return err
	}
	return r.Finish()
}

func (b *batchedMetalDecoder) recordLayer(r recorder, attention metalBatchAttention, layer block, rows int) error {
	d := b.model
	if err := d.recordAttnNorm(r, layer, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	q, k, v := d.q.b, d.k.b, d.v_.b
	qStride, kvStride, kOff, vOff := d.qDim, d.kvDim, 0, 0
	projection := layer.wqkv
	if projection == nil && rows >= layer.minMixedQKVRows {
		projection = layer.wqkvPrefill
	}
	if projection != nil {
		if err := d.recordQKVProjWith(r, projection, layer.qkvBias, rows); err != nil {
			return err
		}
		q, k, v = d.qkv.b, d.qkv.b, d.qkv.b
		qStride = d.qDim + 2*d.kvDim
		kvStride, kOff, vOff = qStride, d.qDim, d.qDim+d.kvDim
	} else if err := d.recordSeparateQKV(r, layer, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if err := attention.RecordBatchedAttentionF16KV(q, k, v, d.dinv.b, layer.kC, layer.vC, d.attn.b, b.states[:2*rows],
		d.h, d.kvH, d.dk, qStride, kvStride, kOff, vOff, d.posDiv, d.scale, layer.ropeInterleaved); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if err := d.recordOProj(r, layer, rows); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if err := d.recordFFNSublayer(r, nil, layer, rows); err != nil {
		return err
	}
	return recordBarrier(r)
}

type metalBatchLogits struct {
	buf        buffer
	rows, cols int
}

func (l *metalBatchLogits) Rows() int { return l.rows }
func (l *metalBatchLogits) Cols() int { return l.cols }
func (l *metalBatchLogits) DownloadF32(dst []float32) error {
	if l.buf == nil || len(dst) != l.rows*l.cols {
		return fmt.Errorf("nlp/gpu: invalid Metal batch logits download")
	}
	return l.buf.DownloadF32(dst)
}
func (l *metalBatchLogits) ToHost() (*tensor.Tensor, error) {
	t := tensor.New(tensor.F32, tensor.Shape{l.rows, l.cols})
	if err := l.DownloadF32(t.Storage().F32()); err != nil {
		return nil, err
	}
	return t, nil
}
func (l *metalBatchLogits) Free() {
	if l.buf != nil {
		l.buf.Release()
		l.buf = nil
	}
}
