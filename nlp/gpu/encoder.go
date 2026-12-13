package gpu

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
	result := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
		rows := len(tokens)
		if lastOnly {
			rows = 1
		}
		out := make([]float32, rows*d.d)
		if err := d.runPrefillChunk(tokens, 0, lastOnly, false, prefillResult{hidden: out}); err != nil {
			return nil, err
		}
		result[i] = out
	}
	return result, nil
}
