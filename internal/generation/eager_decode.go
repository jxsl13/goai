package generation

// EagerDecode binds a model's tensor backend and one sequence's state.
// Step writes every logit row, only the last row, or just updates the cache.
type EagerDecode struct {
	Vocab, Context int
	Step           func(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error
	// Close releases resources owned by the eager sequence, when present.
	Close func() error
}
