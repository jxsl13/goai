//go:build !purego && !race

package linalg

//go:noescape
func reflect16(panel, v *float64, n int, beta float64, sums *[16]float64, col int)

//go:noescape
func reflect8(panel, v *float64, n int, beta float64, sums *[16]float64, col int)

func vectorReflect(panel, v []float64, beta float64, width int) bool {
	switch width {
	case 16:
		reflect16(&panel[0], &v[0], len(v), beta, nil, 0)
	case 8:
		reflect8(&panel[0], &v[0], len(v), beta, nil, 0)
	default:
		return false
	}
	return true
}

// QRPitch returns the working width for a panel of up to 16 columns.
func QRPitch(width int) int {
	if width > 8 {
		return 16
	}
	if width >= 4 {
		return 8
	}
	return width
}

// BuildPanel computes vᵀv in the column being eliminated and applies
// its reflector to the rest of the panel. The caller has already
// saved that column and only changed the first entry of v.
func BuildPanel(panel, v []float64, width, col int) (float64, bool) {
	if (width != 8 && width != 16) || col < 0 || col >= width || len(v) == 0 || len(panel)/width < len(v) {
		return 0, false
	}
	var sums [16]float64
	panel[col] = v[0]
	if width == 16 {
		reflect16(&panel[0], &v[0], len(v), 0, &sums, col)
	} else {
		reflect8(&panel[0], &v[0], len(v), 0, &sums, col)
	}
	return sums[col], true
}
