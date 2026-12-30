package linalg

// subtractRows updates a contiguous row using count rows of src and
// strided weights. LU and Cholesky require the same ascending order.
func subtractRows(row, src, weights []float64, stride, step, count int) {
	first := cholVectors(row, src, weights, stride, step, count)
	for ; first+4 <= len(row); first += 4 {
		dst := row[first:][:4]
		a, b, c, d := dst[0], dst[1], dst[2], dst[3]
		pos := first
		for k := range count {
			w := weights[k*step]
			v := src[pos:][:4]
			a -= w * v[0]
			b -= w * v[1]
			c -= w * v[2]
			d -= w * v[3]
			pos += stride
		}
		dst[0], dst[1], dst[2], dst[3] = a, b, c, d
	}
	for j := first; j < len(row); j++ {
		sum := row[j]
		pos := j
		for k := range count {
			sum -= weights[k*step] * src[pos]
			pos += stride
		}
		row[j] = sum
	}
}
