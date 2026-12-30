package linalg

// ReflectPanel applies H = I - beta*v*vᵀ to a row-major panel with
// len(v) rows and 1..16 independent columns in ascending row order.
func ReflectPanel(panel, v []float64, beta float64, width int) {
	if width < 1 || width > 16 || len(v) == 0 || len(panel)/width < len(v) {
		panic("invalid Householder panel")
	}
	if width == 1 {
		var dot float64
		for i, x := range v {
			dot += x * panel[i]
		}
		dot *= beta
		for i, x := range v {
			panel[i] -= dot * x
		}
		return
	}
	if vectorReflect(panel, v, beta, width) {
		return
	}
	var tmp [16]float64
	sums := tmp[:width]
	for i, x := range v {
		row := panel[i*width:][:width]
		for j, y := range row {
			sums[j] += x * y
		}
	}
	for j := range sums {
		sums[j] *= beta
	}
	for i, x := range v {
		row := panel[i*width:][:width]
		for j, y := range sums {
			row[j] -= y * x
		}
	}
}
