package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
)

type qwen35Capture struct {
	hidden, zero buffer
	verifyPair   bool
}

// qwen35MetalMTP uses a single full-attention decoder block with its own KV.
type qwen35MetalMTP struct {
	draft              *Decoder
	merge              quantLinear
	enorm, hnorm, zero buffer
	hidden, pairs      growBuffer
}

func newQwen35MetalMTP(model *nlp.Qwen35MTP, ctx, slots int, ops backendOps) (*qwen35MetalMTP, error) {
	d, err := newQwen35Decoder(&model.Decoder, ctx, slots, ops, nil)
	if err != nil {
		return nil, err
	}
	d.mappedEmbed = &model.Decoder.TokEmb
	w, err := ops.mapQWeight(model.Merge)
	if w == nil && (err == nil || err == backend.ErrQuantUnsupported) {
		merge := model.Merge
		w, err = ops.uploadQWeight(merge.Weight, uint32(merge.QT), merge.Out, merge.In)
	}
	if err != nil {
		d.Release()
		return nil, err
	}
	d.qweights = append(d.qweights, w)
	mk := d.mkBuf(&err)
	m := &qwen35MetalMTP{
		draft: d, merge: quantLinear{w: w}, enorm: mk(model.EmbeddingNorm).b, hnorm: mk(model.HiddenNorm).b,
		zero: mk(make([]float32, d.d)).b,
	}
	if err != nil {
		d.Release()
		return nil, err
	}
	d.ops.mapQWeight = nil
	return m, nil
}

func (m *qwen35MetalMTP) release() {
	m.hidden.release()
	m.pairs.release()
	m.draft.Release()
}

func (m *qwen35MetalMTP) uploadEmbeddings(tokens []int) error {
	d := m.draft
	host := d.batchEmbedHost(len(tokens))
	if err := d.gatherEmbeddings(host, tokens); err != nil {
		return err
	}
	return d.dx.b.UploadF32(host)
}

func (m *qwen35MetalMTP) recordMerge(r recorder, hidden buffer, hiddenRow, rows int) error {
	d := m.draft
	width := d.d
	pairs, err := m.pairs.ensure(&d.ops, rows*2*width)
	if err != nil {
		return err
	}
	return firstErr(
		r.Blit(hidden, hiddenRow*width, d.xn2.b, 0, rows*width),
		d.norm(r, d.dx.b, m.enorm, nil, d.xn.b, rows),
		recordBarrier(r),
		d.norm(r, d.xn2.b, m.hnorm, nil, d.mo.b, rows),
		recordBarrier(r),
		r.Copy2D(d.xn.b, 0, width, pairs, 0, 2*width, rows, width),
		r.Copy2D(d.mo.b, 0, width, pairs, width, 2*width, rows, width),
		recordBarrier(r),
		m.merge.record(r, pairs, d.dx.b, rows),
		recordBarrier(r),
	)
}

// advance consumes embeddings paired with earlier target residuals. The
// residuals stay resident across target and draft command buffers.
func (m *qwen35MetalMTP) advance(tokens []int, pos, hiddenRow int, prefill, predict bool) (int, error) {
	d := m.draft
	rows, width := len(tokens), d.d
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return 0, err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	if err := m.uploadEmbeddings(tokens); err != nil {
		return 0, err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return 0, err
	}
	defer r.Free()
	if err := m.recordMerge(r, m.hidden.b, hiddenRow, rows); err != nil {
		return 0, err
	}
	if !predict {
		err = m.recordCache(r, pos, 0, rows)
		if prefill {
			err = firstErr(err, recordBarrier(r), r.Blit(m.hidden.b, rows*width, m.hidden.b, 0, width))
		}
		return 0, firstErr(err, r.Finish())
	}
	s, err := d.qwen35.scratch(&d.ops, rows)
	if err != nil {
		return 0, err
	}
	features, err := d.modelRecorders(r)
	if err != nil {
		return 0, err
	}
	if err := firstErr(
		d.recordQwen35Block(r, &features, s, d.blocks[0], pos, rows, 1, false),
		d.norm(r, d.dx.b, d.gFinal.b, nil, d.xn.b, 1),
		recordBarrier(r),
		d.recordLogits(r, d.logits.b, 1),
		r.Finish(),
	); err != nil {
		return 0, err
	}
	argmax, ok := d.logits.b.(deviceArgmaxNer)
	if !ok {
		return 0, fmt.Errorf("nlp/gpu: Qwen3.5 draft requires device argmax")
	}
	return argmax.ArgmaxN(d.v)
}

func (m *qwen35MetalMTP) recordCache(r recorder, pos, slot, rows int) error {
	d := m.draft
	b := d.blocks[0]
	return firstErr(
		d.recordAttnNorm(r, b, rows),
		recordBarrier(r),
		b.wk.record(r, d.xn.b, d.k.b, rows),
		b.wv.record(r, d.xn.b, d.v_.b, rows),
		recordBarrier(r),
		r.RMSNorm(d.k.b, b.kN, d.k.b, rows*d.kvH, d.dk, b.kNEps),
		recordBarrier(r),
		r.RoPE(d.k.b, d.dinv.b, d.k.b, rows, d.kvDim, d.kvH, d.dk, d.half, pos, d.posDiv),
		recordBarrier(r),
		d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, (slot*d.maxLen+pos)*d.kvDim, rows*d.kvDim),
	)
}

// runQwen35PromptChunk commits the target and, when requested, the paired
// draft prefix before a recurrent checkpoint is saved.
func (d *Decoder) runQwen35PromptChunk(tokens []int, pos int, last bool, logits []float32, mtp *qwen35MetalMTP) error {
	result := prefillResult{logits: logits}
	if mtp != nil {
		capture := qwen35Capture{hidden: mtp.hidden.b}
		if pos == 0 {
			capture.zero = mtp.zero
		}
		result.capture = &capture
	}
	if err := d.runPrefillChunk(tokens, pos, true, !last, result); err != nil || mtp == nil {
		return err
	}
	_, err := mtp.advance(tokens, pos, 0, true, false)
	return err
}

func (d *Decoder) generateQwen35MTP(prompt []int, maxNew int, sampler nlp.TokenSampler, cfg generation.Config) ([]int, error) {
	if err := d.validatePrefill(prompt, 0); err != nil {
		return nil, err
	}
	q := d.qwen35
	if q.mtp == nil {
		var err error
		q.mtp, err = q.loadMTP()
		if err != nil {
			return nil, err
		}
	}
	m := q.mtp
	if err := d.allocQwen35Pair(); err != nil {
		return nil, err
	}
	rows := max(2, q.prefillChunkRows(len(prompt)))
	hidden, err := m.hidden.ensure(&d.ops, (rows+1)*d.d)
	if err != nil {
		return nil, err
	}
	if q.prefix != nil {
		if _, err := d.prefillQwen35(prompt, nil, m); err != nil {
			return nil, err
		}
	} else {
		for pos := 0; pos < len(prompt); {
			end := pos + q.prefillChunkRows(len(prompt)-pos)
			if err := d.runQwen35PromptChunk(prompt[pos:end], pos, end == len(prompt), nil, m); err != nil {
				return nil, err
			}
			pos = end
		}
	}
	argmax, ok := d.logits.b.(deviceArgmaxNer)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 MTP requires device argmax")
	}
	next, err := argmax.ArgmaxN(d.v)
	if err != nil {
		return nil, err
	}
	out := append([]int(nil), prompt...)
	limit := min(maxNew, d.maxLen-len(prompt))
	pos, hiddenRow := len(prompt), 0
	accepted := -1
	var pick [2]int32
	for len(out)-len(prompt) < limit {
		out = append(out, next)
		if cfg.Stop(next, sampler) || len(out)-len(prompt) == limit {
			break
		}
		tokens, draftPos := []int{next}, pos
		if accepted >= 0 {
			// Catch up the accepted guess and predict from the pending token
			// in one draft block pass.
			tokens, draftPos = []int{accepted, next}, pos-1
		}
		guess, err := m.advance(tokens, draftPos, hiddenRow, false, true)
		if err != nil {
			return nil, err
		}
		window := []int{next, guess}
		if err := d.runPrefillChunk(window, pos, false, false, prefillResult{capture: &qwen35Capture{hidden: hidden, verifyPair: true}}); err != nil {
			return nil, err
		}
		logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, 2, d.v)
		if err != nil {
			return nil, err
		}
		selectRows, ok := logits.(deviceArgmaxRows)
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Qwen3.5 verifier requires device argmax")
		}
		if err := selectRows.ArgmaxRowsInto(d.v, pick[:]); err != nil {
			return nil, err
		}
		pos++
		hiddenRow, next, accepted = 1, int(pick[0]), -1
		if next != guess {
			d.commitQwen35Pair(pos, 0)
			continue
		}
		pos++
		d.commitQwen35Pair(pos, 1)
		out = append(out, guess)
		if cfg.Stop(guess, sampler) || len(out)-len(prompt) == limit {
			break
		}
		next, accepted = int(pick[1]), guess
	}
	return out, nil
}

// allocQwen35Pair reserves both candidate states once. The verifier retains
// the parent and writes separate first-token and two-token recurrent states.
func (d *Decoder) allocQwen35Pair() error {
	state, _ := d.qwen35.checkpointSizes()
	for _, b := range d.blocks {
		if b.dnet == nil {
			continue
		}
		for i, existing := range b.dnet.pair {
			if existing != nil {
				continue
			}
			mem, err := d.ops.scratchBuffer(state)
			if err != nil {
				return err
			}
			d.all = append(d.all, mem)
			b.dnet.pair[i] = mem
		}
	}
	return nil
}

func (d *Decoder) commitQwen35Pair(pos, chosen int) {
	for _, b := range d.blocks {
		if n := b.dnet; n != nil {
			n.state, n.pair[chosen] = n.pair[chosen], n.state
		}
	}
	// History uses position parity. Choosing the first state also selects
	// the first token's history and allows later tokens to overwrite the KV suffix.
	d.qwen35.nextPos = pos
}
