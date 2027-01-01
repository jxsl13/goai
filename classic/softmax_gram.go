package classic

import "github.com/jxsl13/goai/internal/parallel"

// Keep whole groups of four in the same worker's Gram panel.
func softmaxBands(m, nw int) []int {
	if m < 16 || nw == 1 {
		return triangularBands(m, nw)
	}
	groups := m / 4
	cuts := triangularBands(groups, min(groups, nw))
	for i := range cuts {
		cuts[i] *= 4
	}
	cuts[len(cuts)-1] = m
	return cuts
}

// Construct the worker closure once for all Newton steps. Each call
// overwrites just the blocks owned by the supplied class pairs.
func softmaxGramBuilder(grams []float64, offsets []int, sparse softmaxSparse, x []float64, stride int, probs []float64, k int, pairs [][2]int, cuts []int, workers int) func() {
	size := offsets[len(offsets)-1]
	bands := len(cuts) - 1
	tasks := bands * len(pairs)
	build := func(lo, hi int) {
		for t := lo; t < hi; t++ {
			q, band := t/bands, t%bands
			pair := pairs[q]
			block := grams[q*size:][:size]
			if sparse != nil {
				sparse.gram(block, offsets, probs, k, cuts[band], cuts[band+1], pair[0], pair[1])
				continue
			}
			softmaxGramPair(block, offsets, x, stride, probs, k, cuts[band], cuts[band+1], pair[0], pair[1])
		}
	}
	return func() {
		clear(grams[:len(pairs)*size])
		if workers == 1 || tasks == 1 {
			build(0, tasks)
		} else {
			parallel.Rows(tasks, build)
		}
	}
}

// Each worker accumulates a disjoint range of features. Each class
// pair uses the same sample order and multiplication grouping.
func softmaxGramPair(block []float64, offsets []int, x []float64, stride int, probs []float64, k, first, last, c, j int) {
	first = softmaxPanel(block, offsets, x, stride, probs, k, first, last, c, j)
	if first == last {
		return
	}
	n := len(probs) / k
	i := 0
	for ; i+4 <= n; i += 4 {
		var weights [4]float64
		for t := range 4 {
			pr := probs[(i+t)*k:][:k]
			w := -pr[c] * pr[j]
			if c == j {
				w += pr[c]
			}
			weights[t] = w
		}
		weightedGram4(block[offsets[first]:], x[i*stride:][:4*stride], stride, first, last, &weights)
	}
	for ; i < n; i++ {
		pr := probs[i*k:][:k]
		w := -pr[c] * pr[j]
		if c == j {
			w += pr[c]
		}
		row := x[i*stride:][:stride]
		for a := first; a < last; a++ {
			wa := w * row[a]
			dst := block[offsets[a]:offsets[a+1]]
			for b, v := range row[a&^3:] {
				dst[b] += wa * v
			}
		}
	}
}

// Only the lower triangle of H is read by cholSolveTo. The two
// class orientations share the same feature-pair coefficient.
func softmaxHessian(h [][]float64, grams []float64, offsets []int, k int, invN, eps float64) {
	m := len(offsets) - 1
	for c := range k {
		for j := c; j < k; j++ {
			block := grams[:offsets[m]]
			grams = grams[len(block):]
			for a := range m {
				row := block[offsets[a]+a%4 : offsets[a+1]]
				for b := a; b < m; b++ {
					g := row[b-a] * invN
					h[b*k+j][a*k+c] = g
					if c != j && a != b {
						h[b*k+c][a*k+j] = g
					}
				}
			}
		}
	}
	// Reproduce successive diagonal additions on damping retries.
	prev := 0.
	for value := 1e-8; value <= eps; value *= 10 {
		for i := range h {
			h[i][i] += value - prev
		}
		prev = value
	}
}

// softmaxPanel returns the first feature left for the scalar or short
// band loop. Bound the work in each assembly call for very wide inputs.
func softmaxPanel(block []float64, offsets []int, x []float64, stride int, probs []float64, k, first, last, c, j int) int {
	end := last &^ 3
	if first%4 != 0 || end <= first || len(probs)/k < 16 || stride > 512 {
		return first
	}
	// A single feature left at the end of the packed triangle needs
	// only its diagonal entry. Accumulate it alongside the same weights.
	tail := last == end+1 && last == len(offsets)-1
	var diagonal float64
	if tail {
		diagonal = block[offsets[end]]
	}
	var weights [64]float64
	for i := 0; i < len(probs)/k; i += len(weights) {
		count := min(len(weights), len(probs)/k-i)
		for t := range count {
			pr := probs[(i+t)*k:][:k]
			w := -pr[c] * pr[j]
			if c == j {
				w += pr[c]
			}
			weights[t] = w
		}
		if tail {
			for t, w := range weights[:count] {
				v := x[(i+t)*stride+end]
				diagonal += (w * v) * v
			}
		}
		gramPanel4(block[offsets[first]:], x[i*stride:], weights[:count], stride, first, end)
	}
	if tail {
		block[offsets[end]] = diagonal
		return last
	}
	return end
}

func softmaxSolve(h [][]float64, b, x []float64) error {
	return solveGram(h, b, x, len(b))
}
