package gpu

import (
	"fmt"
	"slices"
	"sync/atomic"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

const (
	qwen4Arch       = "qwen4exp"
	qwen4NGramTable = "per_layer_token_embd.weight"
)

// Scratch buffers of a Qwen4 step. qwen4Decoder.widths holds the floats per row.
const (
	qwen4Streams      = iota // residual streams
	qwen4Normed              // normalized streams, or the gated n-gram values
	qwen4Weights             // gate input, followed by the stream weights if packed
	qwen4Inject              // stream weights of checkpoints that store them apart
	qwen4Low                 // activated gate input
	qwen4Gate                // stream gates, or the n-gram keys
	qwen4Embed               // n-gram embeddings
	qwen4Tokens              // token IDs, one per four floats
	qwen4Conv                // input of the n-gram convolution
	qwen4IndexKeys           // indexer keys
	qwen4IndexQueries        // indexer queries
	qwen4Selected            // selected blocks
	qwen4ScratchCount
)

// qwen4ScoreFloats bounds the scores of the rows that select blocks or attend
// to them at once. A pass over 512 rows takes several dispatches.
const qwen4ScoreFloats = 4 << 20

type qwen4Scratch [qwen4ScratchCount]buffer

type qwen4Mix struct {
	gain                     buffer
	down, inject, packed, up linear
}

type qwen4Layer struct {
	mixer, ffn   qwen4Mix
	q, k         linear // indexer of an attention layer, or nil
	qGain, kGain buffer
}

// qwen4Decoder holds what Qwen4 adds to the weights and state of a Qwen3.5
// decoder: residual streams, block selection and n-gram embeddings.
type qwen4Decoder struct {
	c      nlp.Qwen4Config
	model  *nlp.QuantQwen4
	layers []qwen4Layer
	head   qwen4Mix
	widths [qwen4ScratchCount]int
	step   qwen4Scratch
	wide   [qwen4ScratchCount]growBuffer
	scores growBuffer

	// The n-gram layer. history and recent hold the convolution inputs and the
	// token IDs before the next position of each slot.
	key, value                   linear
	keyGain, queryGain, convGain buffer
	filter, history, recent      buffer

	embedHost, tokenHost, recentHost []float32
	ids                              []int32
	runs                             [][4]uint32
	rowRuns                          []uint32
	rowsRead, readTime, readWait     atomic.Int64
	ahead                            *qwen4ReadAhead // or nil
}

// loadHybrid returns the model behind a Qwen3.5 or Qwen4 checkpoint. For
// Qwen4 the first result is the part that it shares with Qwen3.5.
func loadHybrid(raw *gguf.RawFileHandle) (*nlp.QuantQwen35, *nlp.QuantQwen4, error) {
	if raw.Metadata["general.architecture"] != qwen4Arch {
		model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
		return model, nil, err
	}
	model, err := nlp.QuantQwen4FromGGUF(raw)
	if err != nil {
		return nil, nil, err
	}
	return model.Hybrid(), model, nil
}

func (cfg metalBatchConfig) validateQwen4() error {
	switch {
	case cfg.q8KV:
		return fmt.Errorf("nlp/gpu: Qwen4 needs binary16 KV")
	case cfg.disk != nil:
		return fmt.Errorf("nlp/gpu: the KV disk cache does not support Qwen4")
	case len(cfg.lora) > 0 || len(cfg.controlVector) > 0:
		return fmt.Errorf("nlp/gpu: Qwen4 supports neither LoRA adapters nor control vectors")
	}
	return nil
}

func qwen4ScratchWidths(m *nlp.QuantQwen4) [qwen4ScratchCount]int {
	c := m.Config
	wide := c.Streams * c.Dim
	widths := [qwen4ScratchCount]int{
		qwen4Streams: wide, qwen4Normed: wide, qwen4Weights: c.StreamRank + c.Streams, qwen4Low: c.StreamRank, qwen4Gate: wide,
	}
	for _, layer := range m.Layers {
		if layer.MixerMix.Inject != nil || layer.FFNMix.Inject != nil {
			widths[qwen4Inject] = c.Streams
		}
	}
	if c.NGramLayer >= 0 {
		widths[qwen4Embed], widths[qwen4Tokens], widths[qwen4Conv] = m.NGrams.Width(), 4, wide
	}
	if c.IndexBlock > 0 {
		widths[qwen4IndexKeys] = c.IndexDim
		widths[qwen4IndexQueries] = c.IndexHeads * c.IndexDim
		widths[qwen4Selected] = c.IndexBudget / c.IndexBlock
	}
	return widths
}

// qwen4MemoryProfile extends the profile of the shared part.
func qwen4MemoryProfile(raw *gguf.RawFileHandle, m *nlp.QuantQwen4) (ModelMemory, error) {
	memory, err := hybridMemoryProfile(raw, m.Hybrid())
	if err != nil {
		return ModelMemory{}, err
	}
	c := m.Config
	var row int64
	for _, width := range qwen4ScratchWidths(m) {
		row += 4 * int64(width)
	}
	memory.ScratchPerRow += row
	memory.FixedScratch += row
	if c.IndexBlock > 0 {
		attention := int64(0)
		for _, recurrent := range c.Recurrent {
			if !recurrent {
				attention++
			}
		}
		memory.KVPerToken[kvF16] += 2 * int64(c.IndexDim) * attention
		memory.FixedScratch += 4 * qwen4ScoreFloats
	}
	if c.NGramLayer >= 0 {
		memory.StatePerStream += 4 * int64(qwen4HistoryFloats(c)+qwen4RecentFloats(c))
	}
	memory.SupportsQ8KV = false
	memory.MergedExpertRow = 0
	delete(memory.KVPerToken, kvQ8)
	return memory, nil
}

func qwen4HistoryFloats(c nlp.Qwen4Config) int {
	return (c.NGramKernel - 1) * c.NGramSize * c.Streams * c.Dim
}

func qwen4RecentFloats(c nlp.Qwen4Config) int { return 4 * (c.NGramSize - 1) }

// attachQwen4 uploads the Qwen4 part of m to a decoder of its shared part.
func (d *Decoder) attachQwen4(m *nlp.QuantQwen4, slots int, ops backendOps) error {
	c := m.Config
	if c.Dim%4 != 0 || c.NGramLayer >= 0 && c.NGramSize < 2 {
		return fmt.Errorf("nlp/gpu: unsupported Qwen4 geometry")
	}
	var err error
	mk, qlin := d.mkBuf(&err), d.quantLinears(ops, &err)
	linearOf := func(w *nn.QuantLinear) linear {
		if w == nil {
			return nil
		}
		return qlin(w)
	}
	mix := func(w *nlp.QuantQwen4Mix) qwen4Mix {
		return qwen4Mix{gain: mk(w.Norm).b, down: linearOf(w.Down), inject: linearOf(w.Inject), packed: linearOf(w.DownInject), up: linearOf(w.Up)}
	}
	q := &qwen4Decoder{c: c, model: m, widths: qwen4ScratchWidths(m)}
	d.qwen35.qwen4 = q
	for _, layer := range m.Layers {
		w := qwen4Layer{mixer: mix(layer.MixerMix), ffn: mix(layer.FFNMix)}
		if ix := layer.Index; ix != nil {
			w.q, w.k, w.qGain, w.kGain = qlin(ix.Q), qlin(ix.K), mk(ix.QNorm).b, mk(ix.KNorm).b
		}
		if n := layer.NGram; n != nil {
			q.key, q.value = qlin(n.Key), qlin(n.Value)
			q.keyGain, q.queryGain, q.convGain = mk(n.KeyNorm).b, mk(n.QueryNorm).b, mk(n.ConvNorm).b
			// The kernel reads the channels of one tap together.
			filter := make([]float32, len(n.Conv))
			wide := c.Streams * c.Dim
			for i, v := range n.Conv {
				filter[i%c.NGramKernel*wide+i/c.NGramKernel] = v
			}
			q.filter = mk(filter).b
			q.history = mk(make([]float32, slots*qwen4HistoryFloats(c))).b
			q.recentHost = make([]float32, slots*qwen4RecentFloats(c))
			q.recent = mk(q.recentHost).b
		}
		if err != nil {
			return err
		}
		q.layers = append(q.layers, w)
	}
	q.head = mix(m.Head)
	for i, width := range q.widths {
		if width > 0 {
			q.step[i] = mk(make([]float32, width)).b
		}
	}
	if err != nil {
		return err
	}
	if c.IndexBlock > 0 {
		_, err = q.scoreBuffer(d, 1)
	}
	return err
}

func (q *qwen4Decoder) attentionShape(d *Decoder, rows int) gpudecode.BlockAttention {
	return gpudecode.BlockAttention{Rows: rows, Heads: d.h, KVHeads: d.kvH, HeadDim: d.dk, RotaryDim: d.rotaryDim,
		Block: q.c.IndexBlock, Budget: q.c.IndexBudget / q.c.IndexBlock, PosDiv: d.posDiv, Scale: d.scale}
}

func (q *qwen4Decoder) scoreBuffer(d *Decoder, rows int) (buffer, error) {
	width := max(d.maxLen/q.c.IndexBlock, q.attentionShape(d, 1).ScoreFloats())
	return q.scores.ensure(&d.ops, min(rows, max(1, qwen4ScoreFloats/width))*width)
}

func (q *qwen4Decoder) scratch(ops *backendOps, rows int) (qwen4Scratch, error) {
	if rows == 1 {
		return q.step, nil
	}
	var out qwen4Scratch
	for i, width := range q.widths {
		if width == 0 {
			continue
		}
		b, err := q.wide[i].ensure(ops, rows*width)
		if err != nil {
			return out, err
		}
		out[i] = b
	}
	return out, nil
}

func (q *qwen4Decoder) release() {
	for i := range q.wide {
		q.wide[i].release()
	}
	q.scores.release()
	if q.ahead != nil {
		<-q.ahead.done
		q.ahead = nil
	}
	_ = q.model.Close()
}

// stateFloats is the state per slot beyond the recurrent layers.
func (q *qwen4Decoder) stateFloats() int {
	if q == nil || q.history == nil {
		return 0
	}
	return qwen4HistoryFloats(q.c) + qwen4RecentFloats(q.c)
}

// moveState applies move to each state buffer and its floats per slot.
func (q *qwen4Decoder) moveState(move func(b buffer, n int) error) error {
	if q == nil || q.history == nil {
		return nil
	}
	return firstErr(move(q.history, qwen4HistoryFloats(q.c)), move(q.recent, qwen4RecentFloats(q.c)))
}

// sequenceRuns groups the rows of a batch into consecutive positions of one
// slot: (first row, rows, slot, first position).
func (q *qwen4Decoder) sequenceRuns(states []uint32) [][4]uint32 {
	q.runs, q.rowRuns = q.runs[:0], q.rowRuns[:0]
	for i := range len(states) / 2 {
		slot, pos := states[2*i], states[2*i+1]
		if n := len(q.runs); n > 0 && q.runs[n-1][2] == slot && q.runs[n-1][3]+q.runs[n-1][1] == pos {
			q.runs[n-1][1]++
		} else {
			q.runs = append(q.runs, [4]uint32{uint32(i), 1, slot, pos})
		}
		run := q.runs[len(q.runs)-1]
		if run[3] == 0 {
			slot |= 1 << 31
		}
		q.rowRuns = append(q.rowRuns, run[0], slot)
	}
	return q.runs
}

// uploadNGrams reads the n-gram embeddings of a batch. All earlier commands
// of the affected slots have completed.
func (b *batchedMetalDecoder) uploadNGrams(tokens []int, states []uint32) error {
	d := b.model
	if d.qwen35 == nil || d.qwen35.qwen4 == nil || d.qwen35.qwen4.history == nil {
		return nil
	}
	q := d.qwen35.qwen4
	rows, width := len(tokens), q.widths[qwen4Embed]
	s, err := q.scratch(&d.ops, rows)
	if err != nil {
		return err
	}
	q.embedHost = slices.Grow(q.embedHost[:0], rows*width)[:rows*width]
	q.tokenHost = slices.Grow(q.tokenHost[:0], 4*rows)[:4*rows]
	q.ids = q.ids[:0]
	for i, token := range tokens {
		q.ids = append(q.ids, int32(token))
		q.tokenHost[4*i] = float32(token) // exact below 2^24
	}
	// The host reads the recent tokens before the pass that would fold them.
	if err := firstErr(b.settleFolds(), q.recent.DownloadF32(q.recentHost)); err != nil {
		return err
	}
	begin, keep := time.Now(), q.c.NGramSize-1
	history := make([]int32, 0, keep)
	for _, run := range q.sequenceRuns(states[:2*rows]) {
		first, n, slot := int(run[0]), int(run[1]), int(run[2])
		history = history[:0]
		for i := keep - min(keep, int(run[3])); i < keep; i++ {
			history = append(history, int32(q.recentHost[4*(slot*keep+i)]))
		}
		read, err := q.readNGrams(q.embedHost[first*width:(first+n)*width], q.ids[first:first+n], history)
		if err != nil {
			return err
		}
		q.rowsRead.Add(int64(read))
	}
	q.readWait.Add(int64(time.Since(begin)))
	for _, run := range q.runs {
		if seq := b.slots[run[2]]; seq != nil && run[1] > 1 {
			q.readAhead(seq.prompt, int(run[3]+run[1]), int(run[1]))
		}
	}
	return firstErr(s[qwen4Embed].UploadF32(q.embedHost), s[qwen4Tokens].UploadF32(q.tokenHost))
}

// qwen4ReadAhead reads the rows of the next prompt tokens while the GPU
// computes the current ones.
type qwen4ReadAhead struct {
	tokens, history []int32
	data            []float32
	rows            int
	err             error
	done            chan struct{}
}

func (q *qwen4Decoder) readAhead(prompt []int, pos, n int) {
	n = min(n, len(prompt)-pos)
	if n < 1 || q.ahead != nil {
		return
	}
	begin := max(0, pos-q.c.NGramSize+1)
	ids := make([]int32, 0, pos+n-begin)
	for _, id := range prompt[begin : pos+n] {
		ids = append(ids, int32(id))
	}
	a := &qwen4ReadAhead{tokens: ids[pos-begin:], history: ids[:pos-begin], done: make(chan struct{}),
		data: make([]float32, n*q.widths[qwen4Embed])}
	q.ahead = a
	go func() {
		defer close(a.done)
		begin := time.Now()
		a.rows, a.err = q.model.ReadNGrams(a.data, a.tokens, a.history)
		q.readTime.Add(int64(time.Since(begin)))
	}()
}

// readNGrams fills dst from the read-ahead if it covers the same tokens.
func (q *qwen4Decoder) readNGrams(dst []float32, tokens, history []int32) (int, error) {
	if a := q.ahead; a != nil && len(tokens) > 1 {
		<-a.done
		q.ahead = nil
		if a.err == nil && len(tokens) <= len(a.tokens) && slices.Equal(a.tokens[:len(tokens)], tokens) && slices.Equal(a.history, history) {
			copy(dst, a.data)
			return a.rows, nil
		}
	}
	begin := time.Now()
	defer func() { q.readTime.Add(int64(time.Since(begin))) }()
	return q.model.ReadNGrams(dst, tokens, history)
}

// nGramReads needs no lock, so that it does not wait for a running step.
func (b *batchedMetalDecoder) nGramReads() nlp.Qwen4RowReads {
	if b.model == nil || b.model.qwen35 == nil || b.model.qwen35.qwen4 == nil {
		return nlp.Qwen4RowReads{}
	}
	q := b.model.qwen35.qwen4
	return nlp.Qwen4RowReads{Rows: int(q.rowsRead.Load()), Time: time.Duration(q.readTime.Load()), Wait: time.Duration(q.readWait.Load())}
}

// qwen4Recording is the state of recording one Qwen4 forward pass.
type qwen4Recording struct {
	b   *batchedMetalDecoder
	d   *Decoder
	q   *qwen4Decoder
	r   recorder
	rec gpudecode.HybridStreamRecorder
	s   qwen4Scratch

	// The weights with which d.dx still has to be added to the streams.
	pending        buffer
	stride, offset int
}

func (p *qwen4Recording) shape(rows int) gpudecode.StreamShape {
	return gpudecode.StreamShape{Rows: rows, Streams: p.q.c.Streams, Dim: p.q.c.Dim}
}

// step adds the pending block output and normalizes the streams. A nil gain
// skips the second part.
func (p *qwen4Recording) step(gain buffer, rows int) error {
	var block, normed buffer
	if p.pending != nil {
		block = p.d.dx.b
	}
	if gain != nil {
		normed = p.s[qwen4Normed]
	} else if block == nil {
		return nil
	}
	err := p.rec.StreamStep(p.s[qwen4Streams], block, p.pending, gain, normed, p.shape(rows), p.stride, p.offset, p.d.eps)
	p.pending = nil
	return firstErr(err, recordBarrier(p.r))
}

// mix computes the input of a block in d.xn and clears d.dx for its output.
func (p *qwen4Recording) mix(w qwen4Mix, rows int) error {
	c, s := p.q.c, &p.s
	if err := p.step(w.gain, rows); err != nil {
		return err
	}
	down, stride := w.down, c.StreamRank
	var pending buffer
	offset := 0
	if w.packed != nil {
		down, stride, offset, pending = w.packed, c.StreamRank+c.Streams, c.StreamRank, s[qwen4Weights]
	}
	if err := down.record(p.r, s[qwen4Normed], s[qwen4Weights], rows); err != nil {
		return err
	}
	weightStride := stride
	if w.inject != nil {
		pending, weightStride = s[qwen4Inject], c.Streams
		if err := w.inject.record(p.r, s[qwen4Normed], pending, rows); err != nil {
			return err
		}
	}
	err := firstErr(
		recordBarrier(p.r),
		p.rec.StreamGateInput(s[qwen4Weights], s[qwen4Low], rows, c.Streams, c.StreamRank, stride),
		recordBarrier(p.r),
		w.up.record(p.r, s[qwen4Low], s[qwen4Gate], rows),
		recordBarrier(p.r),
		p.rec.StreamMix(s[qwen4Normed], s[qwen4Gate], p.d.xn.b, p.d.dx.b, p.shape(rows)),
		recordBarrier(p.r),
	)
	p.pending, p.stride, p.offset = pending, weightStride, offset
	return err
}

// ngrams adds the n-gram embeddings to all streams and advances their state.
func (p *qwen4Recording) ngrams(gd qwen35BatchRecorder, rows int, states []uint32, spans []metalTokenSpan) error {
	q, c, s, r := p.q, p.q.c, &p.s, p.r
	if err := p.step(nil, rows); err != nil {
		return err
	}
	runs, conv := q.sequenceRuns(states), s[qwen4Conv]
	verify := len(spans) > 0 && spans[0].verify
	if verify {
		conv = p.b.folds.conv
	}
	wide, value := c.Streams*c.Dim, p.d.xn.b
	if err := firstErr(
		q.key.record(r, s[qwen4Embed], s[qwen4Gate], rows),
		q.value.record(r, s[qwen4Embed], value, rows),
		recordBarrier(r),
		p.rec.NGramGate(s[qwen4Streams], s[qwen4Gate], value, q.queryGain, q.keyGain, q.convGain, s[qwen4Normed], conv, p.shape(rows), p.d.eps),
		recordBarrier(r),
		p.rec.NGramConv(s[qwen4Streams], s[qwen4Normed], conv, q.history, q.filter, q.rowRuns, wide, c.NGramKernel, c.NGramSize),
		recordBarrier(r),
	); err != nil {
		return err
	}
	if verify { // recordFolds advances the state over the accepted rows
		return firstErr(r.Blit(s[qwen4Tokens], 0, p.b.folds.tokens, 0, rows*q.widths[qwen4Tokens]), recordBarrier(r))
	}
	advance := func(spans [][4]uint32) error {
		return q.advanceNGrams(r, gd, conv, s[qwen4Tokens], spans)
	}
	if len(spans) == 1 && spans[0].replay != nil {
		// The checkpoint excludes the last row, see recordReplayPrefix.
		last, slot := uint32(rows-1), runs[0][2]
		if err := advance([][4]uint32{{0, last, slot, runs[0][3]}}); err != nil {
			return err
		}
		offset := p.d.deltaStateFloats()
		if err := firstErr(q.moveState(func(b buffer, n int) error {
			start := offset
			offset += n
			return r.Blit(b, int(slot)*n, spans[0].replay.data, start, n)
		}), recordBarrier(r)); err != nil {
			return err
		}
		return advance([][4]uint32{{last, 1, slot, runs[0][3] + last}})
	}
	return advance(runs)
}

// advanceNGrams moves the n-gram state of the slots in spans past their rows.
func (q *qwen4Decoder) advanceNGrams(r recorder, gd qwen35BatchRecorder, conv, tokens buffer, spans [][4]uint32) error {
	c, wide := q.c, q.c.Streams*q.c.Dim
	return firstErr(
		gd.GatedDeltaHistory(conv, q.history, (c.NGramKernel-1)*c.NGramSize, wide, wide, spans),
		gd.GatedDeltaHistory(tokens, q.recent, c.NGramSize-1, 4, 4, spans),
		recordBarrier(r),
	)
}

// index stores the indexer keys of an attention layer.
func (p *qwen4Recording) index(layer, rows int, states []uint32) (gpudecode.BlockIndex, error) {
	c, d, w, pool := p.q.c, p.d, p.q.layers[layer], p.b.paged
	ix := gpudecode.BlockIndex{
		Table: pool.table, Slabs: pool.index[layer], TableStride: pool.stride,
		Dim: c.IndexDim, Block: c.IndexBlock, RotaryDim: d.rotaryDim, PosDiv: d.posDiv, Eps: d.eps,
	}
	return ix, firstErr(
		w.k.record(p.r, d.xn.b, p.s[qwen4IndexKeys], rows),
		recordBarrier(p.r),
		p.rec.AppendBlockIndex(ix, p.s[qwen4IndexKeys], w.kGain, d.dinv.b, states),
	)
}

func (p *qwen4Recording) attention(s qwen35Scratch, layer, outputRows int, states []uint32, tiled bool) error {
	b, d, c, w := p.b, p.d, p.q.c, p.q.layers[layer]
	if w.k == nil {
		return b.recordPagedQwen35Attention(p.r, s, d.blocks[layer], layer, outputRows, states, tiled)
	}
	rows, budget := len(states)/2, c.IndexBudget/c.IndexBlock
	ix, err := p.index(layer, rows, states)
	if err != nil {
		return err
	}
	sparse := false
	for i := range outputRows {
		sparse = sparse || (int(states[2*i+1])+1)/c.IndexBlock > budget
	}
	if !sparse { // every row sees all of its blocks
		return b.recordPagedQwen35Attention(p.r, s, d.blocks[layer], layer, outputRows, states, tiled)
	}
	scores, err := p.q.scoreBuffer(d, outputRows)
	if err != nil {
		return err
	}
	appendKV, ok := b.paged.appender(p.r)
	if !ok {
		return missingRecorderFeature(d.ops.name, "paged KV append")
	}
	block := &d.blocks[layer]
	queries, selected := p.s[qwen4IndexQueries], p.s[qwen4Selected]
	if err := firstErr(
		w.q.record(p.r, d.xn.b, queries, outputRows),
		d.recordQwen35AttentionInputs(p.r, s, *block, rows),
		recordBarrier(p.r),
		p.rec.SelectBlocks(ix, queries, w.qGain, d.dinv.b, scores, selected, states[:2*outputRows], c.IndexHeads, budget),
		appendKV(d.k.b, d.v_.b, d.dinv.b, b.paged.table, b.paged.slabs[layer], states,
			d.kvH, d.dk, d.rotaryDim, d.kvDim, 0, 0, b.paged.stride, d.posDiv, 1, block.ropeInterleaved),
		recordBarrier(p.r),
		p.rec.PagedBlockAttention(d.q.b, d.dinv.b, selected, scores, d.attn.b, b.paged.table, b.paged.slabs[layer], states, b.paged.stride,
			p.q.attentionShape(d, outputRows)),
	); err != nil {
		return err
	}
	return d.recordQwen35AttentionOutput(p.r, s, *block, outputRows)
}

// recordQwen4Layers leaves the output projection's input for the selected
// rows in d.xn. The mixers and feed-forward networks are those of Qwen3.5.
// They read d.xn and add their output to d.dx, which mix has cleared.
func (b *batchedMetalDecoder) recordQwen4Layers(r recorder, rows int, states []uint32, spans []metalTokenSpan, selected []int, cacheOnly bool) error {
	d := b.model
	q := d.qwen35.qwen4
	features, err := d.modelRecorders(r)
	if err != nil {
		return err
	}
	native, ok := r.(qwen35BatchRecorder)
	rec, streams := r.(gpudecode.HybridStreamRecorder)
	if !ok || !streams {
		return missingRecorderFeature(d.ops.name, "Qwen4 streams")
	}
	s, err := d.qwen35.scratch(&d.ops, rows)
	if err != nil {
		return err
	}
	p := &qwen4Recording{b: b, d: d, q: q, r: r, rec: rec}
	if p.s, err = q.scratch(&d.ops, rows); err != nil {
		return err
	}
	batch, decodeRows, err := b.qwen35Batch(rows, states, spans)
	if err != nil {
		return err
	}
	if err := b.recordFolds(r, native); err != nil {
		return err
	}
	x, wide := p.s[qwen4Streams], q.c.Streams*d.d
	for i := range q.c.Streams {
		if err := r.Copy2D(d.dx.b, 0, d.d, x, i*d.d, wide, rows, d.d); err != nil {
			return err
		}
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	for i, layer := range d.blocks {
		last := i == len(d.blocks)-1
		if i == q.c.NGramLayer {
			if err := p.ngrams(native, rows, states, spans); err != nil {
				return err
			}
		}
		if err := p.mix(q.layers[i].mixer, rows); err != nil {
			return err
		}
		outputRows := rows
		if last && len(selected) > 0 && leadingRows(selected) {
			outputRows = len(selected)
		}
		switch {
		case layer.dnet != nil:
			err = d.recordQwen35DeltaRows(r, native, batch.layerScratch(s, i), layer, rows, batch)
		case last && cacheOnly:
			appendKV, ok := b.paged.appender(r)
			if !ok {
				return missingRecorderFeature(d.ops.name, "paged KV append")
			}
			if q.layers[i].k != nil {
				_, err = p.index(i, rows, states)
			}
			err = firstErr(err, b.recordPagedQwen35KV(r, appendKV, i, rows, states))
		default:
			err = p.attention(s, i, outputRows, states, len(spans) > 0)
		}
		if err = firstErr(err, recordBarrier(r)); err != nil || last && cacheOnly {
			return err
		}
		if last && selected != nil {
			if !leadingRows(selected) {
				if err := p.pack(rows, selected); err != nil {
					return err
				}
			}
			rows = len(selected)
		}
		if err := firstErr(
			p.mix(q.layers[i].ffn, rows),
			d.recordQwen35FFN(r, features.experts, layer, rows, decodeRows == 0 && len(spans) == 1),
			recordBarrier(r),
		); err != nil {
			return err
		}
	}
	return p.mix(q.head, rows)
}

// pack moves the streams of the selected rows to the front.
func (p *qwen4Recording) pack(rows int, selected []int) error {
	if err := p.step(nil, rows); err != nil {
		return err
	}
	x, tmp, wide := p.s[qwen4Streams], p.s[qwen4Normed], p.q.c.Streams*p.d.d
	for i, row := range selected {
		if err := p.r.Blit(x, row*wide, tmp, i*wide, wide); err != nil {
			return err
		}
	}
	return firstErr(recordBarrier(p.r), p.r.Blit(tmp, 0, x, 0, len(selected)*wide), recordBarrier(p.r))
}
