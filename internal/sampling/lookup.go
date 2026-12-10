// Package sampling contains probability draws shared by the NLP decoders.
package sampling

import "math/rand/v2"

// Draw samples an index from a normalized distribution.
func Draw(p []float64, rng *rand.Rand) int {
	u := rng.Float64()
	var cumulative float64
	for i, mass := range p {
		cumulative += mass
		if u < cumulative {
			return i
		}
	}
	return len(p) - 1
}

// VerifyLookup verifies deterministic proposals against successive target rows.
// It requests a row only when all preceding proposals have been accepted.
func VerifyLookup(guesses []int, target func(int) []float64, rng *rand.Rand) []int {
	out := make([]int, 0, len(guesses)+1)
	for i, guess := range guesses {
		p := target(i)
		coin := rng.Float64()
		if coin >= p[guess] {
			return append(out, drawExcept(p, guess, rng))
		}
		out = append(out, guess)
	}
	return append(out, Draw(target(len(guesses)), rng))
}

// After rejection, max(0, target - pointMass) excludes the proposed token.
// Sum in vocabulary order to preserve seeded results even near rounding boundaries.
func drawExcept(p []float64, excluded int, rng *rand.Rand) int {
	var total float64
	for i, mass := range p {
		if i != excluded && mass > 0 {
			total += mass
		}
	}
	if total == 0 {
		return Draw(p, rng)
	}
	u := rng.Float64() * total
	var cumulative float64
	for i, mass := range p {
		if i != excluded && mass > 0 {
			cumulative += mass
		}
		if u < cumulative {
			return i
		}
	}
	return len(p) - 1
}
