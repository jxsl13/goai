package gpu

import (
	"slices"

	"github.com/jxsl13/goai/internal/generation"
)

// causalMetalEncoder reads normalized hidden rows without a vocabulary
// projection. The token IDs identify the live prefix in its contiguous KV.
type causalMetalEncoder struct {
	decoder *Decoder
	last    []int     // tokens of the last sequence written to contiguous KV
	shared  int       // its prefix computed independently, starting at position zero
	lastRow []float32 // owned copy of that sequence's final normalized row
}

func (e *causalMetalEncoder) Release() {
	e.last = nil
	e.lastRow = nil
	e.decoder.Release()
}

func (e *causalMetalEncoder) ForwardBatch(sequences [][]int) ([][]float32, error) {
	e.last = e.last[:0]
	e.shared = 0
	d := e.decoder
	result := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
		out := make([]float32, len(tokens)*d.d)
		if err := d.runPrefillChunk(tokens, 0, false, false, prefillResult{hidden: out}); err != nil {
			return nil, err
		}
		result[i] = out
	}
	return result, nil
}

// Bound the number of complete layer graphs retained by one Metal command
// buffer. Eight suffixes had the same latency as two four-suffix submissions.
const maxEncoderSuffixes = 4

// ForwardLastBatch returns only the final normalized row of each sequence.
func (e *causalMetalEncoder) ForwardLastBatch(sequences [][]int) ([][]float32, error) {
	result := make([][]float32, 0, len(sequences))
	if len(sequences) == 0 {
		return result, nil
	}
	d := e.decoder
	common := len(sequences[0]) - 1
	for _, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
		common = generation.SharedPrefix(sequences[0][:common], tokens[:len(tokens)-1])
	}
	if len(sequences) == 1 {
		if slices.Equal(e.last, sequences[0]) {
			return [][]float32{slices.Clone(e.lastRow)}, nil
		}
		common = generation.SharedPrefix(e.last, sequences[0][:common])
	}
	if common < sharedPromptBlock {
		common = 0
	}
	// Reusing a shorter or longer matrix product as this boundary can change
	// its rounding. Match the exact prefix shape used by in-group sharing.
	hit := common > 0 && e.shared == common && slices.Equal(e.last[:common], sequences[0][:common])
	// An interrupted GPU pass may have overwritten only some layers.
	e.last = e.last[:0]
	e.shared = 0
	if common > 0 && !hit {
		if err := d.runPrefillChunk(sequences[0][:common], 0, true, true, prefillResult{}); err != nil {
			return nil, err
		}
	}
	last := sequences[len(sequences)-1]
	for len(sequences) > 0 {
		rows := len(sequences[0]) - common
		n := 1
		for n < min(len(sequences), maxEncoderSuffixes) && len(sequences[n])-common <= metalBatchTile-rows {
			rows += len(sequences[n]) - common
			n++
		}
		if n == 1 {
			out := make([]float32, d.d)
			if err := d.runPrefillChunk(sequences[0][common:], common, true, false, prefillResult{hidden: out}); err != nil {
				return nil, err
			}
			result = append(result, out)
		} else {
			out, err := e.recordSuffixes(sequences[:n], common, rows)
			if err != nil {
				return nil, err
			}
			result = append(result, out...)
		}
		sequences = sequences[n:]
	}
	e.last = append(e.last, last...)
	e.shared = common
	e.lastRow = append(e.lastRow[:0], result[len(result)-1]...)
	return result, nil
}

// Give each suffix the same kernel shapes and KV positions it would have
// alone. A single upload stages all input rows before recording. The last
// normalized row of each document is copied out before scratch is reused.
func (e *causalMetalEncoder) recordSuffixes(group [][]int, shared, rows int) ([][]float32, error) {
	d := e.decoder
	host := d.batchEmbedHost(rows)
	offset, maxRows := 0, 0
	for _, seq := range group {
		suffix := seq[shared:]
		n := len(suffix) * d.d
		if err := d.gatherEmbeddings(host[offset:offset+n], suffix); err != nil {
			return nil, err
		}
		offset += n
		maxRows = max(maxRows, len(suffix))
	}
	in, err := d.ops.newBuffer(host)
	if err != nil {
		return nil, err
	}
	defer in.Release()
	hidden := make([]float32, len(group)*d.d)
	out, err := d.ops.scratchBuffer(len(hidden))
	if err != nil {
		return nil, err
	}
	defer out.Release()
	scratch, err := d.scratchForRows(maxRows)
	if err != nil {
		return nil, err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	r, err := d.ops.newRecorder()
	if err != nil {
		return nil, err
	}
	defer r.Free()
	features, err := d.modelRecorders(r)
	if err != nil {
		return nil, err
	}
	offset = 0
	for i, seq := range group {
		n := len(seq) - shared
		if err := r.Blit(in, offset, d.dx.b, 0, n*d.d); err != nil {
			return nil, err
		}
		offset += n * d.d
		live := n
		for j, b := range d.blocks {
			live, err = d.recordDensePrefillLayer(r, &features, b, densePrefillSpan{pos: shared, rows: n, lastOnly: j == len(d.blocks)-1})
			if err != nil {
				return nil, err
			}
		}
		if err := r.Blit(d.dx.b, (live-1)*d.d, d.dx.b, 0, d.d); err != nil {
			return nil, err
		}
		if err := d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, 1); err != nil {
			return nil, err
		}
		if err := r.Blit(d.xn.b, 0, out, i*d.d, d.d); err != nil {
			return nil, err
		}
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	if err := out.DownloadF32(hidden); err != nil {
		return nil, err
	}
	return slices.Collect(slices.Chunk(hidden, d.d)), nil
}
