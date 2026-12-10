package sampling

import "github.com/jxsl13/goai/internal/fmath"

// Argmax returns the first index with the greatest logit. An empty row or
// a NaN in the first position selects token zero. Later NaNs are ignored.
func Argmax[T float32 | float64](logits []T) int {
	if len(logits) > 0 && logits[0] != logits[0] {
		return 0
	}
	return fmath.Argmax(logits)
}
