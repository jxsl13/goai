package classic

// Each worker accumulates a disjoint range of features. Each class
// pair uses the same sample order and multiplication grouping.
func softmaxGramPair(block []float64, offsets []int, x []float64, stride int, probs []float64, k, first, last, c, j int) {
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
