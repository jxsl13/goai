//go:build !purego && !race

package linalg

//go:noescape
func reflect16(panel, v *float64, n int, beta float64)

//go:noescape
func reflect8(panel, v *float64, n int, beta float64)

func vectorReflect(panel, v []float64, beta float64, width int) bool {
	switch width {
	case 16:
		reflect16(&panel[0], &v[0], len(v), beta)
	case 8:
		reflect8(&panel[0], &v[0], len(v), beta)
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
