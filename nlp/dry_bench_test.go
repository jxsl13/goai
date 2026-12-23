package nlp

import (
	"math/rand/v2"
	"testing"
)

// BenchmarkApplyDRY measures repeated token groups with frequent sequence breakers.
func BenchmarkApplyDRY(b *testing.B) {
	const vocab, L = 32000, 2048
	logits := make([]float64, vocab)
	for i := range logits {
		logits[i] = float64((i % 251)) * 0.01
	}
	// Repeated sequences include breaker IDs 10 and 13.
	hist := make([]int, L)
	for i := range hist {
		hist[i] = (i % 37) + 5
	}
	s := &Sampler{
		DRYMultiplier: 0.8,
		DRYBase:       1.75,
		DRYAllowedLen: 2,
		DRYRange:      L,
		DRYBreakers:   []int{0, 1, 2, 10, 13},
	}
	work := make([]float64, vocab)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		copy(work, logits) // applyDRY mutates in place
		s.applyDRY(work, hist)
	}
}

// The long history controls distinguish long repeated runs from heterogeneous
// text and from repeated records whose closing delimiter is a DRY breaker.
func BenchmarkDRYLongHistory(b *testing.B) {
	const n = 16384
	for _, name := range []string{"constant", "period16", "period16-with-break", "mixed"} {
		b.Run(name, func(b *testing.B) {
			history := make([]int, n)
			rng := rand.New(rand.NewPCG(1234, 5678))
			s := &Sampler{DRYMultiplier: 0.8, DRYBase: 1.75, DRYAllowedLen: 2}
			for i := range history {
				switch name {
				case "constant":
					history[i] = 9
				case "mixed":
					history[i] = rng.IntN(32000)
				default:
					history[i] = i%16 + 5
				}
			}
			if name == "period16-with-break" {
				s.DRYBreakers = []int{5}
			}
			for _, variant := range []string{"original", "linear"} {
				b.Run(variant, func(b *testing.B) {
					logits := make([]float64, 32000)
					b.ReportAllocs()
					for b.Loop() {
						clear(logits)
						if variant == "original" {
							drySuffixOracle(s, logits, history)
						} else {
							s.applyDRY(logits, history)
						}
					}
				})
			}
		})
	}
}
