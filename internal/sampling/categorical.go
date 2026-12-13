package sampling

// Categorical draws in token order using a previously generated uniform variate.
func Categorical(probs []float64, u float64) int {
	var cum float64
	for i, p := range probs {
		cum += p
		if u <= cum {
			return i
		}
	}
	// Fall-through. For a well-formed distribution this is reachable only by
	// floating-point rounding — the accumulated cum can land a few ulps below a u
	// very close to 1 — so the answer is the last token whose cumulative interval
	// really does contain 1: the last one with NON-ZERO probability. Returning a bare
	// len(probs)−1 instead would emit the last vocabulary id, which after any
	// truncation filter is almost always a masked, zero-probability token (§B73).
	for i := len(probs) - 1; i >= 0; i-- {
		if probs[i] > 0 {
			return i
		}
	}
	return Argmax(probs) // degenerate input (empty or no positive mass)
}
