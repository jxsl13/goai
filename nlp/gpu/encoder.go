package gpu

import "github.com/jxsl13/goai/internal/generation"

// causalMetalEncoder uses the dense Metal prefill graph and reads the final
// normalized activations without running a vocabulary projection.
type causalMetalEncoder struct{ decoder *Decoder }

func (e *causalMetalEncoder) Release() { e.decoder.Release() }

func (e *causalMetalEncoder) ForwardBatch(sequences [][]int) ([][]float32, error) {
	return e.forward(sequences, false)
}

// ForwardLastBatch returns only the final normalized row of each sequence.
func (e *causalMetalEncoder) ForwardLastBatch(sequences [][]int) ([][]float32, error) {
	return e.forward(sequences, true)
}

func (e *causalMetalEncoder) forward(sequences [][]int, lastOnly bool) ([][]float32, error) {
	d := e.decoder
	shared := 0
	for i, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
		if lastOnly && len(sequences) > 1 {
			if i == 0 {
				shared = len(tokens) - 1
			} else {
				shared = generation.SharedPrefix(sequences[0][:shared], tokens[:len(tokens)-1])
			}
		}
	}
	// Causal prefixes are independent of the suffix. Keep the final token
	// private even for duplicate inputs so each prompt produces a row.
	// A short common marker does not justify another prefill dispatch.
	if shared < sharedPromptBlock {
		shared = 0
	} else {
		if err := d.runPrefillChunk(sequences[0][:shared], 0, true, true, prefillResult{}); err != nil {
			return nil, err
		}
	}
	result := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		rows := len(tokens)
		if lastOnly {
			rows = 1
		}
		out := make([]float32, rows*d.d)
		if err := d.runPrefillChunk(tokens[shared:], shared, lastOnly, false, prefillResult{hidden: out}); err != nil {
			return nil, err
		}
		result[i] = out
	}
	return result, nil
}
