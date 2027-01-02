package half

// ScaleAdd writes alpha*x+y, or just alpha*x when y is nil. Inputs
// widen exactly and results round through FP32 once per output word.
func ScaleAdd(dst, x, y []uint16, alpha float64, bf bool) {
	var left, right [256]float32
	for i := 0; i < len(dst); i += len(left) {
		n := min(len(dst)-i, len(left))
		a, b := left[:n], right[:n]
		if bf {
			WidenBF16Words(a, x[i:][:n])
		} else {
			WidenF16Words(a, x[i:][:n])
		}
		if y != nil {
			if bf {
				WidenBF16Words(b, y[i:][:n])
			} else {
				WidenF16Words(b, y[i:][:n])
			}
			for j, v := range a {
				a[j] = float32(alpha*float64(v) + float64(b[j]))
			}
		} else {
			for j, v := range a {
				a[j] = float32(alpha * float64(v))
			}
		}
		if bf {
			NarrowBF16Words(dst[i:][:n], a)
		} else {
			NarrowF16Words(dst[i:][:n], a)
		}
	}
}
