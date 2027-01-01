package nlp

import "github.com/jxsl13/goai/internal/bf16amx"

func init() {
	// Eight inputs fill the portable projection loop. Smaller SIMD batches
	// changed a greedy continuation in the Mini checkpoint comparison.
	if bf16amx.Available() {
		nemotronTransformerMinRows = 8
	}
}
