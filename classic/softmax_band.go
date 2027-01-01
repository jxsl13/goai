package classic

import (
	"fmt"
	"math"
)

// Every compressed row ends with the intercept. Among its features,
// the widest span bounds every weighted Gram entry, for all classes
// and Newton iterations. The intercept rows remain dense.
func (s softmaxSparse) bandwidth(d int) int {
	if s == nil || d < 32 {
		return 0
	}
	width := 1
	for _, row := range s {
		if len(row) > 1 {
			width = max(width, row[len(row)-2].index-row[0].index+1)
			if width > d/3 {
				return 0
			}
		}
	}
	return width
}

// Store the lower triangle in feature-major order. Within a feature,
// all free classes can interact. Row i ends at its diagonal, so its
// first stored column is i+1-len(h[i]).
func softmaxBandRows(d, k, width int) [][]float64 {
	p := (d + 1) * k
	h := make([][]float64, p)
	data := make([]float64, d*k*width*k+k*p)
	for i := range h {
		start := 0
		if i < d*k {
			start = max(0, (i/k+1-width)*k)
		}
		n := i + 1 - start
		h[i] = data[:n:n]
		data = data[n:]
	}
	return h
}

// Expand only stored entries, including the last (intercept) slot of
// each feature row. All lower entries are overwritten on damping retries.
func softmaxBandHessian(h [][]float64, grams []float64, offsets []int, k, width int, invN, eps float64) {
	d := len(offsets) - 2
	for c := range k {
		for j := c; j < k; j++ {
			block := grams[:offsets[d+1]]
			grams = grams[len(block):]
			for a := 0; a <= d; a++ {
				row := block[offsets[a]+a%4 : offsets[a+1]]
				for t, v := range row {
					b := a + t
					if t == len(row)-1 {
						b = d
					}
					start := 0
					if b < d {
						start = max(0, b+1-width) * k
					}
					g := v * invN
					h[b*k+j][a*k+c-start] = g
					if c != j && a != b {
						h[b*k+c][a*k+j-start] = g
					}
				}
			}
		}
	}
	prev := 0.
	for value := 1e-8; value <= eps; value *= 10 {
		for _, row := range h {
			row[len(row)-1] += value - prev
		}
		prev = value
	}
}

// Cholesky creates no fill before the first stored column. Preserve
// the dense solver's subtraction order within the shared prefix.
func softmaxBandSolve(h [][]float64, b, x []float64, k, width int) error {
	for i, row := range h {
		first := i + 1 - len(row)
		for t, v := range row {
			j := first + t
			other := h[j]
			n := min(t, len(other)-1)
			for l, u := range row[t-n : t] {
				v -= u * other[len(other)-1-n+l]
			}
			if j == i {
				if v <= 0 {
					return fmt.Errorf("classic: matrix not positive definite (pivot %g at %d)", v, i)
				}
				row[t] = math.Sqrt(v)
			} else {
				row[t] = v / other[len(other)-1]
			}
		}
		v := b[i]
		for j, u := range row[:len(row)-1] {
			v -= u * x[first+j]
		}
		x[i] = v / row[len(row)-1]
	}
	border := len(h) - k
	for i := len(h) - 1; i >= 0; i-- {
		v := x[i]
		for j := i + 1; j < min(border, (i/k+width)*k); j++ {
			row := h[j]
			v -= row[len(row)-1+i-j] * x[j]
		}
		for j := max(border, i+1); j < len(h); j++ {
			v -= h[j][i] * x[j]
		}
		x[i] = v / h[i][len(h[i])-1]
	}
	return nil
}
