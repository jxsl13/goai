package nlp

import "github.com/jxsl13/goai/tensor"

type scoredExpert struct {
	id    int
	score float64
}

// A typical router fits on the caller's stack. Larger expert banks use a
// single allocation shared by all token rows in this forward pass.
func routerRanking(experts int) []scoredExpert {
	const localExperts = 256
	if experts <= localExperts {
		return make([]scoredExpert, localExperts)[:experts]
	}
	return make([]scoredExpert, experts)
}

// selectRouterExperts orders the first k entries by descending score. A strict
// comparison retains the existing selection order for ties and unordered values.
func selectRouterExperts(scores *tensor.Tensor, row int, ranked []scoredExpert, k int) []scoredExpert {
	for i := range ranked {
		ranked[i] = scoredExpert{id: i, score: scores.AtF64(row, i)}
	}
	k = min(k, len(ranked))
	for i := range k {
		best := i
		for j := i + 1; j < len(ranked); j++ {
			if ranked[j].score > ranked[best].score {
				best = j
			}
		}
		ranked[i], ranked[best] = ranked[best], ranked[i]
	}
	return ranked[:k]
}
