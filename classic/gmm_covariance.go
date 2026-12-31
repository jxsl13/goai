package classic

import "math"

// A probability rounded to one can still have a nonzero runner-up.
// Check every component before treating the initial labels as a fixed point.
func sameHardAssignments(resp [][]float64, labels []int) bool {
	for i, row := range resp {
		best := 0
		if len(row) > 1 {
			best = labels[i]
		}
		for c, v := range row {
			if c == best {
				if v != 1 {
					return false
				}
			} else if v != 0 {
				return false
			}
		}
	}
	return true
}

// Reverse feature order so the lower covariance triangle becomes the
// upper triangle used by weightedGram4. This preserves (r*delta_i)*delta_j
// for i>=j, including which product rounds first. Rows are packed in
// input order and zero-weight samples with finite differences can be skipped.
func (m *GaussianMixture) packedCovariance(x, resp [][]float64, c int, buf []float64, stride int) {
	d, mean, s := m.nFeat, m.Means[c], m.cov[c]
	var weights [4]float64
	used := 0
	for i, row := range x {
		w := resp[i][c]
		dst := buf[used*stride:][:d]
		finite := true
		if w == 0 {
			for j, v := range mean {
				if !(math.Abs(row[j]-v) < math.Inf(1)) {
					finite = false
					break
				}
			}
			if finite {
				continue
			}
		}
		for j, v := range mean {
			dst[d-1-j] = row[j] - v
		}
		weights[used] = w
		used++
		if used == 4 {
			weightedGram4(s, buf, stride, 0, d, &weights)
			used = 0
		}
	}
	// The old Cholesky factor is no longer needed. Use its lower
	// triangle for unpacking until the dense covariance is restored.
	tmp := m.chol[c]
	pos := 0
	for i := range d {
		start := i &^ 3
		for j := i; j < d; j++ {
			v := s[pos+j-start]
			for t := range used {
				v += (weights[t] * buf[t*stride+i]) * buf[t*stride+j]
			}
			tmp[d-1-i][d-1-j] = v
		}
		pos += stride - start
	}
	for i := range d {
		copy(s[i*d:][:i+1], tmp[i][:i+1])
	}
}

// A nil mean requests weighted sums. Otherwise accumulate centered
// second moments, keeping the multiplication and sample order.
func gmmMomentScalar(dst, mean []float64, x, resp [][]float64, c int) float64 {
	var sum float64
	if mean == nil {
		for i, row := range x {
			w := resp[i][c]
			sum += w
			for j, v := range row[:len(dst)] {
				dst[j] += w * v
			}
		}
	} else {
		for i, row := range x {
			w := resp[i][c]
			for j, v := range row[:len(dst)] {
				dv := v - mean[j]
				dst[j] += w * dv * dv
			}
		}
	}
	return sum
}
