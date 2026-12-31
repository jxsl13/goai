//go:build !arm64 || purego || race

package linalg

// QRPitch returns the working width for a panel of up to 16 columns.
func QRPitch(width int) int { return width }

// Keep eight independent reductions local for the common panel widths.
// Each sum follows the original row order, including its rounding points.
func vectorReflect(panel, v []float64, beta float64, width int) bool {
	if width != 8 && width != 16 {
		return false
	}
	for col := 0; col < width; col += 8 {
		var a, b, c, d, e, f, g, h float64
		for i, x := range v {
			r := panel[i*width+col:][:8]
			a += x * r[0]
			b += x * r[1]
			c += x * r[2]
			d += x * r[3]
			e += x * r[4]
			f += x * r[5]
			g += x * r[6]
			h += x * r[7]
		}
		a *= beta
		b *= beta
		c *= beta
		d *= beta
		e *= beta
		f *= beta
		g *= beta
		h *= beta
		for i, x := range v {
			r := panel[i*width+col:][:8]
			r[0] -= a * x
			r[1] -= b * x
			r[2] -= c * x
			r[3] -= d * x
			r[4] -= e * x
			r[5] -= f * x
			r[6] -= g * x
			r[7] -= h * x
		}
	}
	return true
}

// BuildPanel leaves the reflector norm and application to the caller.
func BuildPanel(_, _ []float64, _, _ int) (float64, bool) { return 0, false }
