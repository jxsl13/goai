package nlp

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Qwen4Config is the geometry of a Qwen4 decoder (llama.cpp architecture
// "qwen4exp"). It adds three parts to the Qwen3.5 hybrid: several residual
// streams joined by hyper-connections, a block selection in the attention
// layers, and one layer that reads n-gram embeddings.
type Qwen4Config struct {
	Qwen35Config

	Streams    int // parallel residual streams of Dim channels
	StreamRank int // width of the low-rank gate that mixes the streams

	// Attention layers score blocks of consecutive positions with a small
	// indexer. Each query attends to the best blocks and the incomplete tail.
	IndexHeads  int // query heads of the indexer
	IndexDim    int // key width of the indexer
	IndexBlock  int // positions per block, 0 if attention is dense
	IndexBudget int // positions in the selected blocks

	NGramLayer  int // layer that adds the n-gram embeddings, -1 if there is none
	NGramKernel int // taps of its causal convolution
	NGramSize   int // distance between the taps
}

// QuantQwen4 is a Qwen4 decoder whose projections stay in their GGUF encoding.
// Load it with [QuantQwen4FromGGUF]. Inference only.
type QuantQwen4 struct {
	Config Qwen4Config          // model geometry
	TokEmb gguf.QuantTensor     // [Vocab, Dim], rows are decoded on lookup
	Out    *nn.QuantLinear      // output projection, [Dim] -> [Vocab]
	Layers []*QuantQwen4Layer   // decoder blocks
	Head   *QuantQwen4Mix       // joins the streams before the output projection
	NGrams *Qwen4NGramEmbedding // hash embeddings of the preceding tokens, or nil
	base   QuantQwen35          // embedding, mixers, and output projection
	rows   *io.SectionReader    // n-gram table on disk
	files  *gguf.TensorReader   // files behind rows
}

// QuantQwen4Layer holds the parts of a block that Qwen3.5 does not have.
type QuantQwen4Layer struct {
	*QuantQwen35Layer                  // the mixer and the feed-forward network, without norms
	MixerMix          *QuantQwen4Mix   // input of the mixer
	FFNMix            *QuantQwen4Mix   // input of the feed-forward network
	Index             *QuantQwen4Index // block selection of an attention layer, or nil
	NGram             *QuantQwen4NGram // set in the layer that reads n-gram embeddings
}

// QuantQwen4Mix is a hyper-connection. It turns the residual streams into one
// block input and, unless it belongs to the output head, weights the block's
// output for each stream. Down and Inject read the same normalized streams, so
// checkpoints may pack them into one projection.
type QuantQwen4Mix struct {
	Norm       []float32       // RMSNorm gain of each stream, [Streams*Dim]
	Down       *nn.QuantLinear // [Streams*Dim] -> [StreamRank]
	Inject     *nn.QuantLinear // [Streams*Dim] -> [Streams], nil in the output head
	DownInject *nn.QuantLinear // Down followed by Inject, if packed
	Up         *nn.QuantLinear // [StreamRank] -> [Streams*Dim]
}

// QuantQwen4Index scores blocks of positions for sparse attention.
type QuantQwen4Index struct {
	Q     *nn.QuantLinear // [Dim] -> [IndexHeads*IndexDim]
	K     *nn.QuantLinear // [Dim] -> [IndexDim]
	QNorm []float32       // [IndexDim]
	KNorm []float32       // [IndexDim], applied to the mean key of a block
}

// QuantQwen4NGram adds the n-gram embeddings to the residual streams.
type QuantQwen4NGram struct {
	Key       *nn.QuantLinear // embedding -> [Streams*Dim]
	Value     *nn.QuantLinear // embedding -> [Dim]
	KeyNorm   []float32       // [Streams*Dim]
	QueryNorm []float32       // [Streams*Dim]
	ConvNorm  []float32       // [Streams*Dim]
	Conv      []float32       // [Streams*Dim, NGramKernel], oldest tap first
}

// Qwen4DecodeState is the decode state of one sequence.
type Qwen4DecodeState struct {
	base    *Qwen35DecodeState
	history []int32     // the last tokens, for the n-gram hash
	ngrams  []float32   // convolution inputs before the current row
	raw     [][]float32 // per layer, indexer keys of the incomplete block
	pooled  [][]float32 // per layer, one key per complete block
	work    qwen4Workspace
	reads   Qwen4RowReads
}

// Qwen4RowReads counts the n-gram rows read for a sequence or a decoder.
type Qwen4RowReads struct {
	Rows int           // distinct rows of each chunk, added up
	Time time.Duration // duration of the reads
	Wait time.Duration // part of Time that held up the model
}

type qwen4Workspace struct {
	normed, low, mixed, gated, embedding []float32
	down                                 [2]qwen35ProjectionWorkspace
	downGroup                            nn.QuantProjectionWorkspace
	up, key, value, indexK, indexQ       qwen35ProjectionWorkspace
}

// Len reports how many tokens the state has consumed.
func (st *Qwen4DecodeState) Len() int { return st.base.pos }

// RowReads reports the n-gram rows read for this sequence so far.
func (st *Qwen4DecodeState) RowReads() Qwen4RowReads { return st.reads }

// NewDecodeState returns an empty decode state for m.
func (m *QuantQwen4) NewDecodeState() *Qwen4DecodeState { return m.newDecodeState(0) }

func (m *QuantQwen4) newDecodeState(cacheRows int) *Qwen4DecodeState {
	c := m.Config
	st := &Qwen4DecodeState{
		base: m.base.newDecodeState(cacheRows),
		raw:  make([][]float32, c.Layers), pooled: make([][]float32, c.Layers),
	}
	if c.NGramLayer >= 0 {
		st.ngrams = make([]float32, (c.NGramKernel-1)*c.NGramSize*c.Streams*c.Dim)
	}
	return st
}

// DecodeStep consumes token and returns the next-token logits in independent storage.
func (m *QuantQwen4) DecodeStep(ctx *backend.Context, st *Qwen4DecodeState, token int) ([]float32, error) {
	return m.decodeRows(ctx, st, []int{token}, true, nil)
}

func (m *QuantQwen4) decodeRows(ctx *backend.Context, st *Qwen4DecodeState, tokens []int, wantLogits bool, logits *qwen35ProjectionWorkspace) ([]float32, error) {
	c := m.Config
	in, err := m.base.embedRows(st.base, tokens)
	if err != nil {
		return nil, err
	}
	var ngrams *tensor.Tensor
	if c.NGramLayer >= 0 {
		if ngrams, err = m.ngramRows(st, tokens); err != nil {
			return nil, err
		}
	}
	rows, wide := len(tokens), c.Streams*c.Dim
	x := make([]float32, rows*wide)
	for i := range x {
		x[i] = in[i/wide*c.Dim+i%c.Dim]
	}
	var angles []qwen35Angle
	if c.RopeDim > 0 {
		angles = st.base.work.anglesForRows(st.base.pos, rows, c.RopeDim, c.RopeBase)
	}
	first := 0 // rows before it are no longer needed
	for l, layer := range m.Layers {
		if layer.NGram != nil {
			if err := m.addNGrams(ctx, st, layer.NGram, ngrams, x); err != nil {
				return nil, fmt.Errorf("nlp: qwen4 layer %d n-grams: %w", l, err)
			}
		}
		if l == len(m.Layers)-1 {
			first = rows
			if wantLogits {
				first--
			}
		}
		h, inject, err := m.mix(ctx, st, layer.MixerMix, x)
		if err != nil {
			return nil, fmt.Errorf("nlp: qwen4 layer %d: %w", l, err)
		}
		var out []float32
		if layer.Attn != nil {
			var hide func(int, []float32)
			if hide, err = m.selectBlocks(ctx, st, l, h, angles, first); err == nil {
				out, err = m.base.attentionRows(ctx, st.base, l, layer.Attn, h, angles, first, hide)
			}
		} else if out, err = m.base.deltaNetRows(ctx, st.base, l, layer.DeltaNet, h, nil); err == nil {
			out = out[first*c.Dim:]
		}
		if err != nil {
			return nil, fmt.Errorf("nlp: qwen4 layer %d: %w", l, err)
		}
		if first == rows {
			break // the last mixer has advanced the state
		}
		x = x[first*wide:]
		m.combine(x, out, inject, first)
		if h, inject, err = m.mix(ctx, st, layer.FFNMix, x); err != nil {
			return nil, fmt.Errorf("nlp: qwen4 layer %d ffn: %w", l, err)
		}
		if layer.MoE != nil {
			var routed *tensor.Tensor
			if routed, err = layer.MoE.Forward(ctx, h); err == nil {
				out = qwen35ProjectionData(routed)
			}
		} else {
			out, err = qwen35ProjectRows(ctx, &st.base.work.ffn, h, c.Dim, func(row *tensor.Tensor, scratch *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
				return layer.FFN.ForwardWithWorkspace(ctx, row, scratch)
			})
		}
		if err != nil {
			return nil, fmt.Errorf("nlp: qwen4 layer %d ffn: %w", l, err)
		}
		m.combine(x, out, inject, 0)
	}
	st.base.pos += rows
	if !wantLogits {
		return nil, nil
	}
	h, _, err := m.mix(ctx, st, m.Head, x)
	if err != nil {
		return nil, err
	}
	return qwen35Project(ctx, logits, m.Out, h)
}

// mix returns one block input per row of the streams x, and the weights with
// which combine adds the block's output. Both are valid until the next mix.
func (m *QuantQwen4) mix(ctx *backend.Context, st *Qwen4DecodeState, w *QuantQwen4Mix, x []float32) (*tensor.Tensor, qwen35Pair, error) {
	c, work := m.Config, &st.work
	wide := c.Streams * c.Dim
	rows := len(x) / wide
	normed := qwen35Scratch(&work.normed, len(x))
	m.streamNorm(normed, x, w.Norm)
	in := tensor.WrapFloat32(tensor.Shape{rows, wide}, normed)
	var (
		pair qwen35Pair
		err  error
	)
	if w.DownInject == nil && w.Inject == nil {
		pair = qwen35Pair{leftWidth: c.StreamRank, leftStride: c.StreamRank}
		pair.left, err = qwen35Project(ctx, &work.down[0], w.Down, in)
	} else {
		pair, err = qwen35ProjectPair(ctx, &work.downGroup, work.down[:], w.Down, w.Inject, w.DownInject, in, c.StreamRank, c.Streams)
	}
	if err != nil {
		return nil, pair, err
	}
	low := qwen35Scratch(&work.low, rows*c.StreamRank)
	mean := 1 / float32(c.Streams)
	for row := range rows {
		from := pair.left[row*pair.leftStride:][:c.StreamRank]
		for i, v := range from {
			low[row*c.StreamRank+i] = silu32(v * mean)
		}
	}
	gate, err := qwen35Project(ctx, &work.up, w.Up, tensor.WrapFloat32(tensor.Shape{rows, c.StreamRank}, low))
	if err != nil {
		return nil, pair, err
	}
	mixed := qwen35Scratch(&work.mixed, rows*c.Dim)
	parallel.Rows(rows, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			streams, out := normed[row*wide:][:wide], mixed[row*c.Dim:][:c.Dim]
			qwen35ApplyAttentionGate(streams, gate[row*wide:][:wide])
			copy(out, streams)
			for s := 1; s < c.Streams; s++ {
				for i, v := range streams[s*c.Dim:][:c.Dim] {
					out[i] += v
				}
			}
			for i := range out {
				out[i] *= mean
			}
		}
	})
	return tensor.WrapFloat32(tensor.Shape{rows, c.Dim}, mixed), pair, nil
}

// combine adds the block output of each row to every stream. Row 0 of x
// belongs to row first of the weights.
func (m *QuantQwen4) combine(x, out []float32, inject qwen35Pair, first int) {
	c := m.Config
	wide := c.Streams * c.Dim
	for row := range len(x) / wide {
		_, weights := inject.row(first + row)
		block := out[row*c.Dim:][:c.Dim]
		for s, v := range weights {
			scale := 2 * sigmoid32(v/float32(c.Streams))
			stream := x[row*wide+s*c.Dim:][:c.Dim]
			for i, b := range block {
				stream[i] += b * scale
			}
		}
	}
}

// streamNorm normalizes each stream of each row on its own.
func (m *QuantQwen4) streamNorm(dst, x, gain []float32) {
	c := m.Config
	for i := 0; i < len(x); i += c.Dim {
		rmsNormInto(dst[i:i+c.Dim], x[i:i+c.Dim], gain[i%len(gain):][:c.Dim], c.Eps)
	}
}

// selectBlocks appends the indexer keys of all rows of layer l. If a row from
// first on can see more blocks than the budget allows, it returns a function
// that hides the other blocks from that row.
func (m *QuantQwen4) selectBlocks(ctx *backend.Context, st *Qwen4DecodeState, l int, h *tensor.Tensor, angles []qwen35Angle, first int) (func(int, []float32), error) {
	index := m.Layers[l].Index
	if index == nil {
		return nil, nil
	}
	c, work := m.Config, &st.work
	rows, dim, half := h.Shape()[0], c.IndexDim, c.RopeDim/2
	keys, err := qwen35Project(ctx, &work.indexK, index.K, h)
	if err != nil {
		return nil, err
	}
	raw, pooled := st.raw[l], st.pooled[l]
	for row := range rows {
		raw = append(raw, keys[row*dim:][:dim]...)
		if len(raw) < c.IndexBlock*dim {
			continue
		}
		key := raw[:dim]
		for i := range key {
			sum := key[i]
			for j := i + dim; j < len(raw); j += dim {
				sum += raw[j]
			}
			key[i] = sum / float32(c.IndexBlock)
		}
		rmsNormInto(key, key, index.KNorm, c.Eps)
		// A block has the position of its first member, which an earlier call
		// may have consumed.
		start := st.base.pos + row + 1 - c.IndexBlock
		rotateQwen35Head(key, st.base.work.angleAt(start))
		pooled = append(pooled, key...)
		raw = raw[:0]
	}
	st.raw[l], st.pooled[l] = raw, pooled

	budget := c.IndexBudget / c.IndexBlock
	if first == rows || (st.base.pos+rows)/c.IndexBlock <= budget {
		return nil, nil
	}
	in := tensor.WrapFloat32(tensor.Shape{rows - first, c.Dim}, qwen35ProjectionData(h)[first*c.Dim:])
	queries, err := qwen35Project(ctx, &work.indexQ, index.Q, in)
	if err != nil {
		return nil, err
	}
	blocks := len(pooled) / dim
	keep := make([]bool, (rows-first)*blocks)
	scale := float32(1 / math.Sqrt(float64(dim)))
	parallel.Rows(rows-first, func(lo, hi int) {
		scores, order := make([]float32, blocks), make([]int, blocks)
		part := make([]float32, blocks)
		for row := lo; row < hi; row++ {
			visible := (st.base.pos + first + row + 1) / c.IndexBlock
			clear(scores)
			for head := range c.IndexHeads {
				q := queries[(row*c.IndexHeads+head)*dim:][:dim]
				rmsNormInto(q, q, index.QNorm, c.Eps)
				rotateQwen35Head(q, angles[(first+row)*half:][:half])
				qwen35AttentionScores(part[:visible], q, pooled, dim, scale)
				for i, v := range part[:visible] {
					scores[i] += max(v, 0)
				}
			}
			best := order[:visible]
			for i := range best {
				best[i] = i
			}
			if visible > budget {
				slices.SortFunc(best, func(a, b int) int {
					return cmp.Or(cmp.Compare(scores[b], scores[a]), a-b)
				})
				best = best[:budget]
			}
			for _, block := range best {
				keep[row*blocks+block] = true
			}
		}
	})
	hidden := float32(math.Inf(-1))
	return func(row int, scores []float32) {
		visible := len(scores) / c.IndexBlock
		for block, kept := range keep[(row-first)*blocks:][:visible] {
			if !kept {
				for i := range c.IndexBlock {
					scores[block*c.IndexBlock+i] = hidden
				}
			}
		}
	}, nil
}

// angleAt returns the rotation of one position. Call anglesForRows first.
func (work *qwen35Workspace) angleAt(pos int) []qwen35Angle {
	angles := make([]qwen35Angle, len(work.rotaryRates))
	for i, rate := range work.rotaryRates {
		angles[i].sin, angles[i].cos = math.Sincos(float64(pos) * rate)
	}
	return angles
}

// ngramRows reads the n-gram embeddings of tokens and advances the history.
func (m *QuantQwen4) ngramRows(st *Qwen4DecodeState, tokens []int) (*tensor.Tensor, error) {
	ids := make([]int32, len(tokens))
	for i, token := range tokens {
		ids[i] = int32(token)
	}
	dst := qwen35Scratch(&st.work.embedding, len(tokens)*m.NGrams.Width())
	start := time.Now()
	n, err := m.ReadNGrams(dst, ids, st.history)
	if err != nil {
		return nil, err
	}
	st.reads.Rows += n
	elapsed := time.Since(start)
	st.reads.Time += elapsed
	st.reads.Wait += elapsed
	history := append(st.history, ids...)
	keep := min(len(history), m.Config.NGramSize-1)
	st.history = slices.Clone(history[len(history)-keep:])
	return tensor.WrapFloat32(tensor.Shape{len(tokens), m.NGrams.Width()}, dst), nil
}

// addNGrams adds the gated n-gram value and its convolution to all streams.
func (m *QuantQwen4) addNGrams(ctx *backend.Context, st *Qwen4DecodeState, w *QuantQwen4NGram, embedding *tensor.Tensor, x []float32) error {
	c, work := m.Config, &st.work
	wide := c.Streams * c.Dim
	rows := len(x) / wide
	key, err := qwen35Project(ctx, &work.key, w.Key, embedding)
	if err != nil {
		return err
	}
	value, err := qwen35Project(ctx, &work.value, w.Value, embedding)
	if err != nil {
		return err
	}
	query := qwen35Scratch(&work.normed, len(x))
	m.streamNorm(query, x, w.QueryNorm)
	m.streamNorm(key, key, w.KeyNorm)

	// The convolution reads its own input, so keep the earlier rows in front.
	past := len(st.ngrams)
	st.ngrams = append(st.ngrams, make([]float32, len(x))...)
	gated := qwen35Scratch(&work.gated, len(x))
	scale := 1 / math.Sqrt(float64(c.Dim))
	for i := 0; i < len(x); i += c.Dim {
		var dot float32
		for j, k := range key[i : i+c.Dim] {
			dot += k * query[i+j]
		}
		s := float64(dot) * scale
		gate := float32(0.5) // the gate of a zero product
		if s != 0 {
			gate = sigmoid32(float32(math.Copysign(math.Sqrt(max(math.Abs(s), 1e-6)), s)))
		}
		for j, v := range value[i/wide*c.Dim:][:c.Dim] {
			gated[i+j] = v * gate
		}
	}
	m.streamNorm(st.ngrams[past:], gated, w.ConvNorm)
	parallel.Rows(rows, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			for ch := range wide {
				var sum float32
				for tap, weight := range w.Conv[ch*c.NGramKernel:][:c.NGramKernel] {
					sum += weight * st.ngrams[(row+tap*c.NGramSize)*wide+ch]
				}
				x[row*wide+ch] += gated[row*wide+ch] + silu32(sum)
			}
		}
	})
	copy(st.ngrams, st.ngrams[len(x):])
	st.ngrams = st.ngrams[:past]
	return nil
}

// Generate decodes up to maxNew tokens after prompt and returns prompt plus
// the generated tokens.
func (m *QuantQwen4) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	gc := generation.Resolve(opts)
	ctx := NewQuantProjectionContext(m.Out)
	st := m.newDecodeState(qwen35CacheRows(len(prompt), maxNew))
	out := slices.Clone(prompt)
	var logits []float32
	for chunk := range slices.Chunk(prompt, qwen35PrefillRows) {
		var err error
		last := st.Len()+len(chunk) == len(prompt)
		if logits, err = m.decodeRows(ctx, st, chunk, last, &st.base.work.logits); err != nil {
			return nil, err
		}
	}
	for i := range maxNew {
		next := sampleToken(s, tensor.WrapFloat32(tensor.Shape{1, len(logits)}, logits), out)
		out = append(out, next)
		if gc.Stop(next, s) || i == maxNew-1 {
			break
		}
		var err error
		if logits, err = m.decodeRows(ctx, st, []int{next}, true, &st.base.work.logits); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Close releases backend-resident weight copies and the checkpoint files that
// the model opened.
func (m *QuantQwen4) Close() error {
	err := m.base.Close()
	note := func(weights ...*nn.QuantLinear) {
		for _, w := range weights {
			if w != nil {
				err = errors.Join(err, w.Close())
			}
		}
	}
	mix := func(w *QuantQwen4Mix) { note(w.Down, w.Inject, w.DownInject, w.Up) }
	for _, layer := range m.Layers {
		mix(layer.MixerMix)
		mix(layer.FFNMix)
		if layer.Index != nil {
			note(layer.Index.Q, layer.Index.K)
		}
		if layer.NGram != nil {
			note(layer.NGram.Key, layer.NGram.Value)
		}
	}
	mix(m.Head)
	if m.files != nil {
		err = errors.Join(err, m.files.Close())
		m.files = nil
	}
	return err
}

// Hybrid returns the part of m that Qwen3.5 has as well: the mixers and
// feed-forward networks without norms, the embedding and the output
// projection. It shares the weights of m and is not a complete decoder.
func (m *QuantQwen4) Hybrid() *QuantQwen35 { return &m.base }

// ReadNGrams reads the n-gram embeddings of consecutive tokens from the
// checkpoint file and returns the number of distinct rows. See
// [Qwen4NGramEmbedding.LookupTokens] for the layout of dst and history.
func (m *QuantQwen4) ReadNGrams(dst []float32, tokens, history []int32) (int, error) {
	if m.NGrams == nil {
		return 0, fmt.Errorf("nlp: qwen4 checkpoint has no n-gram layer")
	}
	var src io.ReaderAt
	if m.rows != nil {
		src = m.rows
	}
	return m.NGrams.LookupTokens(dst, tokens, history, src)
}
