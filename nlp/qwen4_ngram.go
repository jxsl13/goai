package nlp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/format/gguf"
)

// Qwen4NGramEmbedding looks up Qwen4's per-layer n-gram embedding for a
// token in one sequence. The GGUF handle supplying the table must remain open.
type Qwen4NGramEmbedding struct {
	table       gguf.QuantTensor
	multipliers []uint64
	heads       []qwen4NGramHead
	perGram     int
	eos         int32
	width       int
	scale       float32
}

type qwen4NGramHead struct {
	offset, size, reciprocal uint64
}

const qwen4MaxNGramHeads = 64

// Qwen4NGramEmbeddingFromGGUF reads the hash parameters and retains a view
// of per_layer_token_embd.weight. Token lookup decodes just one row per head.
func Qwen4NGramEmbeddingFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*Qwen4NGramEmbedding, error) {
	if meta["general.architecture"] != "qwen4exp" {
		return nil, fmt.Errorf("nlp: expected qwen4exp GGUF architecture")
	}
	const prefix = "qwen4exp.ple."
	order, _ := meta[prefix+"ngram_size"].(uint32)
	perGram, _ := meta[prefix+"heads_per_ngram"].(uint32)
	// These are the Qwen4 GGUF runtime's limits on n-gram order and head count.
	if order < 2 || order > 8 || perGram == 0 || perGram > qwen4MaxNGramHeads/(order-1) {
		return nil, fmt.Errorf("nlp: invalid Qwen4 n-gram order %d or heads per n-gram %d", order, perGram)
	}
	nHeads := int((order - 1) * perGram)
	eos, ok := meta[prefix+"eos_token_id"].(uint32)
	if !ok || eos > math.MaxInt32 {
		return nil, fmt.Errorf("nlp: invalid Qwen4 n-gram EOS token")
	}
	table := tensors["per_layer_token_embd.weight"]
	if err := table.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: Qwen4 n-gram table: %w", err)
	}
	width, _ := meta["qwen4exp.embedding_length_per_layer_input"].(uint32)
	if width == 0 || uint64(width) != uint64(table.Shape[1]) || table.Shape[1] > math.MaxInt/nHeads {
		return nil, fmt.Errorf("nlp: invalid Qwen4 n-gram table width %d for shape %v", width, table.Shape)
	}
	array := func(key string, length int) ([]uint64, error) {
		items, ok := meta[prefix+key].([]any)
		if !ok || len(items) != length {
			return nil, fmt.Errorf("nlp: expected %d entries in %s%s", length, prefix, key)
		}
		out := make([]uint64, length)
		for i, item := range items {
			out[i], ok = item.(uint64)
			if !ok {
				return nil, fmt.Errorf("nlp: expected uint64 at %s%s[%d]", prefix, key, i)
			}
		}
		return out, nil
	}
	multipliers, err := array("layer_multipliers", int(order))
	if err != nil {
		return nil, err
	}
	offsets, err := array("head_offsets", nHeads)
	if err != nil {
		return nil, err
	}
	sizes, err := array("head_vocab_sizes", nHeads)
	if err != nil {
		return nil, err
	}
	heads := make([]qwen4NGramHead, nHeads)
	for i, size := range sizes {
		offset := offsets[i]
		if size == 0 || size > math.MaxInt32 || offset > math.MaxInt32-size || offset+size > uint64(table.Shape[0]) {
			return nil, fmt.Errorf("nlp: invalid Qwen4 n-gram table range for head %d", i)
		}
		heads[i] = qwen4NGramHead{offset: offset, size: size, reciprocal: math.MaxUint64 / size}
	}
	scale := float32(1)
	if t, ok := tensors["per_layer_token_embd.scale"]; ok {
		if t.GGType != 0 || !slices.Equal(t.Shape, []int{1}) || len(t.Data) != 4 {
			return nil, fmt.Errorf("nlp: invalid Qwen4 n-gram embedding scale")
		}
		scale = math.Float32frombits(binary.LittleEndian.Uint32(t.Data))
	}
	table.Shape = slices.Clone(table.Shape)
	return &Qwen4NGramEmbedding{table: table, multipliers: multipliers, heads: heads,
		perGram: int(perGram), eos: int32(eos), width: int(width) * nHeads, scale: scale}, nil
}

// Width returns the number of float32 features per token.
func (e *Qwen4NGramEmbedding) Width() int { return e.width }

// Heads returns the number of table rows per token.
func (e *Qwen4NGramEmbedding) Heads() int { return len(e.heads) }

// Lookup fills dst with the concatenated head embeddings for token. History
// contains preceding token IDs, oldest first. EOS or a missing predecessor
// (a negative ID) pads the rest of the window with EOS. A current EOS token
// retains its own history. Independent callers can share the embedding table.
func (e *Qwen4NGramEmbedding) Lookup(dst []float32, token int32, history []int32) error {
	if e == nil || e.width == 0 || len(dst) != e.width || token < 0 {
		return fmt.Errorf("nlp: invalid Qwen4 n-gram lookup for token %d and %d features", token, len(dst))
	}
	var rows [qwen4MaxNGramHeads]int
	e.rows(rows[:len(e.heads)], token, history)
	if err := e.table.GatherRowsF32(dst, rows[:len(e.heads)]); err != nil {
		return err
	}
	e.applyScale(dst)
	return nil
}

func (e *Qwen4NGramEmbedding) applyScale(dst []float32) {
	if e.scale != 1 {
		for i := range dst {
			dst[i] *= e.scale
		}
	}
}

// rows computes the table row of each head from the token IDs alone.
func (e *Qwen4NGramEmbedding) rows(dst []int, token int32, history []int32) {
	hash := uint64(token) * e.multipliers[0]
	cut := false
	for back := 1; back < len(e.multipliers); back++ {
		prev := e.eos
		if !cut && back <= len(history) {
			prev = history[len(history)-back]
		}
		if prev < 0 || prev == e.eos {
			prev, cut = e.eos, true
		}
		hash ^= uint64(prev) * e.multipliers[back]
		base := (back - 1) * e.perGram
		for i, head := range e.heads[base : base+e.perGram] {
			// The high product underestimates hash/size by at most one.
			quotient, _ := bits.Mul64(hash, head.reciprocal)
			rem := hash - quotient*head.size
			if rem >= head.size {
				rem -= head.size
			}
			dst[base+i] = int(head.offset + rem)
		}
	}
}

// Concurrent requests keep the queue of an SSD full. Each goroutine waits in
// one small read, so there can be more of them than CPU cores.
const qwen4RowReaders = 32

// LookupTokens fills dst with the embeddings of consecutive tokens, as Lookup
// does for each of them. History contains the token IDs before the first one.
//
// The rows of all tokens are read together: each distinct row once, and
// several at a time. If src is not nil, they come from there instead of the
// table's mapping. It must hold the bytes of per_layer_token_embd.weight, such
// as a section of a [gguf.TensorReader]. LookupTokens returns the number of
// rows read.
func (e *Qwen4NGramEmbedding) LookupTokens(dst []float32, tokens, history []int32, src io.ReaderAt) (int, error) {
	if e == nil || e.width == 0 || len(dst) != e.width*len(tokens) {
		return 0, fmt.Errorf("nlp: invalid Qwen4 n-gram lookup for %d tokens and %d features", len(tokens), len(dst))
	}
	heads := len(e.heads)
	rows := make([]int, heads*len(tokens))
	window := slices.Concat(history[max(0, len(history)-len(e.multipliers)+1):], tokens)
	before := len(window) - len(tokens)
	for i, token := range tokens {
		if token < 0 {
			return 0, fmt.Errorf("nlp: invalid Qwen4 n-gram lookup for token %d", token)
		}
		e.rows(rows[i*heads:][:heads], token, window[:before+i])
	}
	distinct := slices.Clone(rows)
	slices.Sort(distinct)
	distinct = slices.Compact(distinct)
	stride := len(e.table.Data) / e.table.Shape[0]
	data := make([]byte, len(distinct)*stride)
	read := func(i int) error {
		at, out := int64(distinct[i])*int64(stride), data[i*stride:][:stride]
		if src == nil {
			copy(out, e.table.Data[at:])
			return nil
		}
		_, err := src.ReadAt(out, at)
		return err
	}
	var (
		next    atomic.Int64
		readers = min(qwen4RowReaders, len(distinct))
		errs    = make([]error, readers)
		wait    sync.WaitGroup
	)
	for w := range readers {
		wait.Go(func() {
			for errs[w] == nil {
				i := int(next.Add(1)) - 1
				if i >= len(distinct) {
					return
				}
				errs[w] = read(i)
			}
		})
	}
	wait.Wait()
	if err := errors.Join(errs...); err != nil {
		return 0, fmt.Errorf("nlp: read Qwen4 n-gram rows: %w", err)
	}
	for i, row := range rows {
		rows[i], _ = slices.BinarySearch(distinct, row)
	}
	table := gguf.QuantTensor{GGType: e.table.GGType, Shape: []int{len(distinct), e.table.Shape[1]}, Data: data}
	if err := table.GatherRowsF32(dst, rows); err != nil {
		return 0, err
	}
	e.applyScale(dst)
	return len(distinct), nil
}
