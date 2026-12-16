package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
)

type gemmaEmbeddingMetal struct{ decoder *Decoder }

func newGemmaEmbeddingMetal(raw *gguf.RawFileHandle, limit int) (Encoder, error) {
	d, err := newGemma3Metal(raw, limit)
	if err != nil {
		return nil, err
	}
	return &gemmaEmbeddingMetal{decoder: d}, nil
}

func (e *gemmaEmbeddingMetal) Release() {
	if e.decoder != nil {
		e.decoder.Release()
		e.decoder = nil
	}
}

func (e *gemmaEmbeddingMetal) ForwardBatch(sequences [][]int) ([][]float32, error) {
	d := e.decoder
	if d == nil {
		return nil, fmt.Errorf("nlp/gpu: EmbeddingGemma encoder is closed")
	}
	for _, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
	}
	out := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		// Drain transient Metal objects after each sequence, including
		// when a later input in the same batch needs larger scratch.
		run := func() error {
			var err error
			out[i], err = d.encodeGemma(tokens)
			return err
		}
		if scope := d.ops.withDecodeResources; scope != nil {
			if err := scope(run); err != nil {
				return nil, err
			}
		} else if err := run(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Each input needs its full bidirectional context. All layers reuse the
// same Q/K/V scratch without retaining a decoder cache.
func (d *Decoder) encodeGemma(tokens []int) ([]float32, error) {
	rows := len(tokens)
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return nil, err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	host := d.batchEmbedHost(rows)
	if err := d.gatherEmbeddings(host, tokens); err != nil {
		return nil, err
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return nil, err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return nil, err
	}
	defer r.Free()
	attention, ok := r.(interface {
		MHASymmetric(q, k, v, o buffer, rows, heads, kvHeads, dim, radius int, scale float32) error
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: recorder lacks symmetric attention")
	}
	for i, b := range d.blocks {
		if err := firstErr(
			d.recordAttnNorm(r, b, rows),
			d.recordSeparateQKV(r, b, rows),
			d.recordSeparateRotary(r, b, 0, rows, 0),
			attention.MHASymmetric(d.q.b, d.k.b, d.v_.b, d.attn.b, rows, d.h, d.kvH, d.dk, b.attentionWindow/2, d.scale),
			d.recordAttentionFFN(r, nil, b, rows),
		); err != nil {
			return nil, fmt.Errorf("nlp/gpu: EmbeddingGemma layer %d: %w", i, err)
		}
	}
	if err := d.norm(r, d.dx.b, d.gFinal.b, nil, d.xn.b, rows); err != nil {
		return nil, err
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	out := make([]float32, rows*d.d)
	return out, d.xn.b.DownloadF32(out)
}
