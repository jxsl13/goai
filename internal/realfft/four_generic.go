//go:build !arm64 || purego

package realfft

func (s *fftStage) four(dst, src []complex128, _, _ bool) { s.scalarFour(dst, src) }

func startColumns[T float32 | float64](_ *[4][]complex128, _ []complex128, _ []T, _, _, _ int, _ bool) bool {
	return false
}

// Combine conversion of even/odd sample pairs with the unit-root stage.
func startRow[T float32 | float64](work []complex128, row []T) {
	q := len(row) / 4
	a, b, c, d := row[:q], row[q:2*q], row[2*q:3*q], row[3*q:]
	for i := 0; i < q; i += 2 {
		w := complex(float64(a[i]), float64(a[i+1]))
		x := complex(float64(b[i]), float64(b[i+1]))
		y := complex(float64(c[i]), float64(c[i+1]))
		z := complex(float64(d[i]), float64(d[i+1]))
		u, v := w+y, w-y
		sum, diff := x+z, x-z
		t := complex(imag(diff), -real(diff))
		*(*[4]complex128)(work[2*i:]) = [4]complex128{u + sum, v + t, u - sum, v - t}
	}
}

func storeColumns[T float32 | float64](_ []T, _ *[4][]complex128, _, _ int, _ float64) bool {
	return false
}

func storeRow[T float32 | float64](_ []T, _ []complex128, _ float64) bool { return false }

func scatterInverse(_ []complex128, _ *[4][]complex128, _, _ int) bool { return false }
