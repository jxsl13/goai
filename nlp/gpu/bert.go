package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BertEncoder is a device-resident BERT bidirectional encoder — the first non-decoder GPU model in
// nlp/gpu. Unlike the autoregressive Decoder (Step/StepN produce next-token logits over a growing
// KV cache), an encoder runs ONE bidirectional forward over the whole sequence and returns the
// contextualized hidden states [seq, dim]. It is post-LN (LayerNorm AFTER each residual add), attends
// with NO causal mask, and takes its position signal from a learned absolute position embedding —
// so it reuses the existing recorder ops (MHA with causal=0, LayerNorm, GELU MLP, AddBias) with no
// new kernel. Weights are uploaded once; Forward records the encoder into one command buffer.
type BertEncoder struct {
	ops                    backendOps
	dim, heads, dk, inter  int
	maxPos, posOffset      int
	vocab, typeVocab       int
	eps, scale             float32
	tokEmb, posEmb, segEmb *tensor.Tensor // host-side embedding tables (gathered per Forward)
	embLNg, embLNb         buffer
	blocks                 []bertBlock
	all                    []buffer
	qweights               []qweight // resident Q8 projection weights (NewBertQ8CUDA); closed in Release
}

type bertBlock struct {
	wq, wk, wv, wo   linear
	bq, bk, bv, bo   buffer
	attnLNg, attnLNb buffer
	w1, w2           linear
	b1, b2           buffer
	ffnLNg, ffnLNb   buffer
}

func newBertMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*BertEncoder, error) {
	model, err := nlp.QuantBertFromGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if contextLimit < 0 || contextLimit > model.Config.MaxPos {
		return nil, fmt.Errorf("nlp/gpu: BERT context limit %d outside [0,%d]", contextLimit, model.Config.MaxPos)
	}
	if contextLimit > 0 {
		model.Config.MaxPos = contextLimit
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	ops := newMetalDecoderOps(dev)
	mapWeight, err := mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	upload, err := newBertUpload(model.Config, model.TokEmb, model.PosEmb, model.SegEmb, model.EmbLN, model.Layers[0].W1.Out, ops)
	if err != nil {
		return nil, err
	}
	for _, layer := range model.Layers {
		if upload.err != nil {
			break
		}
		weights := [6]linear{
			upload.encodedWeight(mapWeight, layer.Wq), upload.encodedWeight(mapWeight, layer.Wk),
			upload.encodedWeight(mapWeight, layer.Wv), upload.encodedWeight(mapWeight, layer.Wo),
			upload.encodedWeight(mapWeight, layer.W1), upload.encodedWeight(mapWeight, layer.W2),
		}
		upload.addLayer(layer.AttnLN, layer.FFNLN, weights, [6]*tensor.Tensor{layer.Bq, layer.Bk, layer.Bv, layer.Bo, layer.B1, layer.B2})
	}
	return upload.finish()
}

func newBertEncoder(m *nlp.Bert, ops backendOps) (*BertEncoder, error) {
	cfg := m.Config
	cfg.Layers = len(m.Layers)
	if cfg.Layers == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): BERT has no layers", ops.name)
	}
	upload, err := newBertUpload(cfg, m.TokEmb, m.PosEmb, m.SegEmb, m.EmbLN, m.Layers[0].W1.Shape()[1], ops)
	if err != nil {
		return nil, err
	}
	for _, layer := range m.Layers {
		if upload.err != nil {
			break
		}
		a := layer.Attn
		weights := [6]linear{
			upload.hostWeight(a.Wq), upload.hostWeight(a.Wk), upload.hostWeight(a.Wv), upload.hostWeight(a.Wo),
			upload.hostWeight(layer.W1), upload.hostWeight(layer.W2),
		}
		upload.addLayer(layer.AttnLN, layer.FFNLN, weights, [6]*tensor.Tensor{a.Bias["q"], a.Bias["k"], a.Bias["v"], a.Bias["o"], layer.B1, layer.B2})
	}
	return upload.finish()
}

type bertUpload struct {
	encoder *BertEncoder
	err     error
}

func newBertUpload(cfg nlp.BertConfig, token, position, segment *tensor.Tensor, norm *nn.LayerNorm, inter int, ops backendOps) (*bertUpload, error) {
	if cfg.Dim <= 0 || cfg.Heads <= 0 || cfg.Dim%cfg.Heads != 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): dim %d not divisible by heads %d", ops.name, cfg.Dim, cfg.Heads)
	}
	e := &BertEncoder{
		ops: ops, dim: cfg.Dim, heads: cfg.Heads, dk: cfg.Dim / cfg.Heads, inter: inter,
		maxPos: cfg.MaxPos, posOffset: cfg.PosOffset, vocab: cfg.Vocab, typeVocab: cfg.TypeVocab,
		eps: float32(cfg.Eps), tokEmb: token, posEmb: position, segEmb: segment,
		blocks: make([]bertBlock, 0, cfg.Layers),
	}
	e.scale = float32(1 / math.Sqrt(float64(e.dk)))
	u := &bertUpload{encoder: e}
	e.embLNg = u.buffer(flat1D(norm.Gamma))
	e.embLNb = u.buffer(flat1D(norm.Beta))
	return u, nil
}

func (u *bertUpload) buffer(data []float32) buffer {
	if u.err != nil {
		return nil
	}
	buf, err := u.encoder.ops.newBuffer(data)
	if err != nil {
		u.err = err
		return nil
	}
	u.encoder.all = append(u.encoder.all, buf)
	return buf
}

func (u *bertUpload) hostWeight(w *tensor.Tensor) linear {
	if u.err != nil {
		return nil
	}
	in, out := w.Shape()[0], w.Shape()[1]
	quantize := u.encoder.ops.quantizeF32
	if quantize == nil {
		return f32Linear{w: u.buffer(flat2D(w)), k: in, n: out}
	}
	// CUDA can run the Q8 encoder projections as batched tensor-core GEMMs.
	data := tensor.WrapFloat32(tensor.Shape{in, out}, flat2D(w))
	resident, err := quantize(data)
	return u.quantWeight(resident, err)
}

func (u *bertUpload) encodedWeight(mapWeight func(*nn.QuantLinear) (qweight, error), w *nn.QuantLinear) linear {
	if u.err != nil {
		return nil
	}
	resident, err := mapWeight(w)
	if err == backend.ErrQuantUnsupported {
		resident, err = u.encoder.ops.uploadQWeight(w.Weight, uint32(w.QT), w.Out, w.In)
	}
	return u.quantWeight(resident, err)
}

func (u *bertUpload) quantWeight(resident qweight, err error) linear {
	if err != nil {
		u.err = err
		return nil
	}
	u.encoder.qweights = append(u.encoder.qweights, resident)
	return quantLinear{w: resident}
}

func (u *bertUpload) addLayer(attention, ffn *nn.LayerNorm, weights [6]linear, biases [6]*tensor.Tensor) {
	if u.err != nil {
		return
	}
	var b [6]buffer
	for i, bias := range biases {
		if bias != nil {
			b[i] = u.buffer(flat1D(bias))
		}
	}
	layer := bertBlock{
		wq: weights[0], wk: weights[1], wv: weights[2], wo: weights[3], w1: weights[4], w2: weights[5],
		bq: b[0], bk: b[1], bv: b[2], bo: b[3], b1: b[4], b2: b[5],
		attnLNg: u.buffer(flat1D(attention.Gamma)), attnLNb: u.buffer(flat1D(attention.Beta)),
		ffnLNg: u.buffer(flat1D(ffn.Gamma)), ffnLNb: u.buffer(flat1D(ffn.Beta)),
	}
	u.encoder.blocks = append(u.encoder.blocks, layer)
}

func (u *bertUpload) finish() (*BertEncoder, error) {
	if u.err != nil {
		u.encoder.Release()
		return nil, u.err
	}
	return u.encoder, nil
}

// summedEmbedding gathers word + position (+ optional segment) embeddings and sums them on the host —
// the encoder's input before EmbLN. Matches nlp.Bert.Embed. segments may be nil (all-zero).
func (e *BertEncoder) summedEmbedding(out []float32, tokens, segments []int) error {
	var wordRows, posRows, segRows []float32
	if f32EmbeddingTable(e.tokEmb) && f32EmbeddingTable(e.posEmb) &&
		(e.segEmb == nil || f32EmbeddingTable(e.segEmb)) {
		wordRows = e.tokEmb.Storage().F32()[e.tokEmb.Offset():]
		posRows = e.posEmb.Storage().F32()[e.posEmb.Offset():]
		if e.segEmb != nil {
			segRows = e.segEmb.Storage().F32()[e.segEmb.Offset():]
		}
	}
	for i, tok := range tokens {
		if tok < 0 || tok >= e.vocab {
			return fmt.Errorf("nlp/gpu(%s): token %d outside vocab %d", e.ops.name, tok, e.vocab)
		}
		pos := e.posOffset + i
		seg := 0
		if segments != nil {
			seg = segments[i]
		}
		// Bound the segment (token-type) id the same way the token is bounded one line above:
		// unchecked, it indexes segEmb below and panics inside the tensor, where the CPU reference
		// nlp.Bert.Embed returns a clean "ref: embed index %d out of range" for the identical input
		// (§V29 — a malformed input is an error, not a panic). Only models that carry a segment
		// table have a bound: DistilBERT has segEmb nil and typeVocab 0, and never reads seg.
		if e.segEmb != nil && (seg < 0 || seg >= e.typeVocab) {
			return fmt.Errorf("nlp/gpu(%s): segment id %d outside token-type vocab %d", e.ops.name, seg, e.typeVocab)
		}
		row := out[i*e.dim : (i+1)*e.dim]
		if wordRows != nil {
			word := wordRows[tok*e.dim:][:e.dim]
			position := posRows[pos*e.dim:][:e.dim]
			if segRows == nil {
				for j, x := range word {
					row[j] = x + position[j]
				}
			} else {
				segment := segRows[seg*e.dim:][:e.dim]
				for j, x := range word {
					row[j] = (x + segment[j]) + position[j]
				}
			}
			continue
		}
		//perfscan:ignore PS1005 embed gather O(s·d) « transformer forward, sub-1pct
		for j := 0; j < e.dim; j++ {
			v := e.tokEmb.AtF64(tok, j) + e.posEmb.AtF64(pos, j)
			if e.segEmb != nil {
				v += e.segEmb.AtF64(seg, j)
			}
			row[j] = float32(v)
		}
	}
	return nil
}

func f32EmbeddingTable(t *tensor.Tensor) bool {
	return t.Dtype() == tensor.F32 && t.IsContiguous()
}

func recordBertProjection(r recorder, w linear, x, bias, out buffer, rows, width int) error {
	err := w.record(r, x, out, rows)
	if err == nil && bias != nil {
		err = firstErr(recordBarrier(r), r.AddBias(out, bias, out, rows, width))
	}
	return err
}

// Forward runs the encoder over tokens (with optional segment ids) and returns the last hidden state
// [seq, dim] flattened row-major — the transformers last_hidden_state. One recorded command buffer:
// summed-embedding LayerNorm, then per layer a post-LN bidirectional-attention sublayer and a post-LN
// GELU-MLP sublayer.
func (e *BertEncoder) Forward(tokens, segments []int) ([]float32, error) {
	out, err := e.forwardBatch([][]int{tokens}, segments)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// ForwardBatch encodes sequences together with packed projection rows and
// bidirectional attention isolated to each sequence.
func (e *BertEncoder) ForwardBatch(sequences [][]int) ([][]float32, error) {
	return e.forwardBatch(sequences, nil)
}

func (e *BertEncoder) forwardBatch(sequences [][]int, segments []int) (out [][]float32, err error) {
	if scope := e.ops.withDecodeResources; scope != nil {
		err = scope(func() error {
			out, err = e.encodeBatch(sequences, segments)
			return err
		})
		return out, err
	}
	return e.encodeBatch(sequences, segments)
}

func (e *BertEncoder) encodeBatch(sequences [][]int, segments []int) ([][]float32, error) {
	if len(sequences) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): empty BERT batch", e.ops.name)
	}
	maxLength, rows := 0, 0
	for _, tokens := range sequences {
		seq := len(tokens)
		if seq == 0 || seq > e.maxPos-e.posOffset || seq > math.MaxInt32/max(e.dim, e.inter)-rows {
			return nil, fmt.Errorf("nlp/gpu(%s): invalid BERT sequence length %d", e.ops.name, seq)
		}
		rows += seq
		maxLength = max(maxLength, seq)
	}
	if segments != nil && len(segments) != rows {
		return nil, fmt.Errorf("nlp/gpu(%s): segments %d != tokens %d", e.ops.name, len(segments), rows)
	}
	emb := make([]float32, rows*e.dim)
	start := 0
	for _, tokens := range sequences {
		end := start + len(tokens)*e.dim
		if err := e.summedEmbedding(emb[start:end], tokens, segments); err != nil {
			return nil, err
		}
		start = end
	}

	r, err := e.ops.newRecorder()
	if err != nil {
		return nil, err
	}
	defer r.Free()

	// Per-Forward scratch (seq-sized; freed after). x holds the running hidden state.
	var scratchErr error
	var scratch []buffer
	sb := func(n int) buffer {
		if scratchErr != nil {
			return nil
		}
		b, e2 := e.ops.scratchBuffer(n)
		if e2 != nil {
			scratchErr = e2
			return nil
		}
		scratch = append(scratch, b)
		return b
	}
	x := sb(rows * e.dim)
	q := sb(rows * e.dim)
	k := sb(rows * e.dim)
	v := sb(rows * e.dim)
	attn := sb(rows * e.dim)
	ao := sb(rows * e.dim)
	h := sb(rows * e.inter)
	mo := sb(rows * e.dim)
	t := sb(rows * e.dim)
	packed, hasPackedAttention := r.(interface {
		MHASequence(q, k, v, o buffer, offset, rows, heads, dim int, scale float32) error
	})
	var localQ, localK, localV, localOut buffer
	if len(sequences) > 1 && !hasPackedAttention {
		localQ = sb(maxLength * e.dim)
		localK = sb(maxLength * e.dim)
		localV = sb(maxLength * e.dim)
		localOut = sb(maxLength * e.dim)
	}
	freeScratch := func() {
		for _, b := range scratch {
			if b != nil {
				b.Release()
			}
		}
	}
	if scratchErr != nil {
		freeScratch()
		return nil, scratchErr
	}
	defer freeScratch()

	if err := x.UploadF32(emb); err != nil {
		return nil, err
	}
	// Run each projection once for the packed rows, then attend within each sequence.
	err = r.LayerNorm(x, e.embLNg, e.embLNb, x, rows, e.dim, e.eps)
	for _, b := range e.blocks {
		if err = firstErr(err, recordBarrier(r),
			recordBertProjection(r, b.wq, x, b.bq, q, rows, e.dim),
			recordBertProjection(r, b.wk, x, b.bk, k, rows, e.dim),
			recordBertProjection(r, b.wv, x, b.bv, v, rows, e.dim),
			recordBarrier(r)); err != nil {
			return nil, err
		}
		if len(sequences) == 1 {
			err = r.MHA(q, k, v, attn, rows, rows, e.dim, e.heads, e.heads, e.dk, 0, 0, e.scale)
		} else {
			offset := 0
			for _, tokens := range sequences {
				length := len(tokens)
				n := length * e.dim
				if hasPackedAttention {
					err = packed.MHASequence(q, k, v, attn, offset, length, e.heads, e.dk, e.scale)
				} else {
					err = firstErr(
						r.Blit(q, offset, localQ, 0, n), r.Blit(k, offset, localK, 0, n), r.Blit(v, offset, localV, 0, n),
						recordBarrier(r),
						r.MHA(localQ, localK, localV, localOut, length, length, e.dim, e.heads, e.heads, e.dk, 0, 0, e.scale),
						recordBarrier(r), r.Blit(localOut, 0, attn, offset, n),
					)
				}
				if err != nil {
					return nil, err
				}
				offset += n
			}
		}
		err = firstErr(err, recordBarrier(r),
			recordBertProjection(r, b.wo, attn, b.bo, ao, rows, e.dim), recordBarrier(r),
			r.Binary(x, ao, t, binaryAdd), recordBarrier(r),
			r.LayerNorm(t, b.attnLNg, b.attnLNb, x, rows, e.dim, e.eps), recordBarrier(r),
			recordBertProjection(r, b.w1, x, b.b1, h, rows, e.inter), recordBarrier(r),
			r.Unary(h, h, unaryGELU), recordBarrier(r),
			recordBertProjection(r, b.w2, h, b.b2, mo, rows, e.dim), recordBarrier(r),
			r.Binary(x, mo, t, binaryAdd), recordBarrier(r),
			r.LayerNorm(t, b.ffnLNg, b.ffnLNb, x, rows, e.dim, e.eps),
		)
		if err != nil {
			return nil, err
		}
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	data := make([]float32, rows*e.dim)
	if err := x.DownloadF32(data); err != nil {
		return nil, err
	}
	out := make([][]float32, len(sequences))
	start = 0
	for i, tokens := range sequences {
		end := start + len(tokens)*e.dim
		out[i] = data[start:end:end]
		start = end
	}
	return out, nil
}

// Release frees every device buffer held by the encoder.
func (e *BertEncoder) Release() {
	for _, b := range e.all {
		if b != nil {
			b.Release()
		}
	}
	e.all = nil
	for _, w := range e.qweights {
		if w != nil {
			w.Close()
		}
	}
	e.qweights = nil
}
