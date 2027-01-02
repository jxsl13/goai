//go:build !purego

package realfft

//go:noescape
func fourPairs(dst, src, roots *complex128, quarter, width int)

//go:noescape
func firstFour(dst, src *complex128, quarter int)

func (s *fftStage) four(dst, src []complex128) {
	if s.width == 1 {
		firstFour(&dst[0], &src[0], len(src)/4)
		return
	}
	if s.width%2 == 0 {
		fourPairs(&dst[0], &src[0], &s.roots[0], len(src)/4, s.width)
		return
	}
	s.scalarFour(dst, src)
}

//go:noescape
func firstColumns(dst *[4][]complex128, src *complex128, stride, quarter int)

//go:noescape
func firstInverse32(dst *[4][]complex128, src *float32, stride, quarter int)

//go:noescape
func firstInverse64(dst *[4][]complex128, src *float64, stride, quarter int)

//go:noescape
func firstRow32(dst *complex128, src *float32, quarter int)

func startColumns[T float32 | float64](dst *[4][]complex128, temp []complex128, data []T, off, half, h int, inverse bool) bool {
	if !inverse {
		firstColumns(dst, &temp[off], half, h/4)
		return true
	}
	if row, ok := any(data).([]float32); ok {
		firstInverse32(dst, &row[2*off], half, h/4)
	} else {
		firstInverse64(dst, &any(data).([]float64)[2*off], half, h/4)
	}
	return true
}

func startRow[T float32 | float64](work []complex128, row []T) {
	if values, ok := any(row).([]float32); ok {
		firstRow32(&work[0], &values[0], len(values)/8)
	} else {
		firstRow64(&work[0], &any(row).([]float64)[0], len(row)/8)
	}
}

//go:noescape
func firstRow64(dst *complex128, src *float64, quarter int)

//go:noescape
func storeColumns32(dst *float32, src *[4][]complex128, stride, height int, scale float64)

//go:noescape
func storeRow32(dst *float32, src *complex128, count int, scale float64)

func storeColumns[T float32 | float64](dst []T, src *[4][]complex128, stride, height int, scale float64) bool {
	if values, ok := any(dst).([]float32); ok {
		storeColumns32(&values[0], src, stride, height, scale)
		return true
	}
	scatterColumns(nil, &any(dst).([]float64)[0], src, stride, height, scale)
	return true
}

func scatterInverse(dst []complex128, src *[4][]complex128, stride, height int) bool {
	scatterColumns(&dst[0], nil, src, stride, height, 1)
	return true
}

func storeRow[T float32 | float64](dst []T, src []complex128, scale float64) bool {
	if values, ok := any(dst).([]float32); ok && len(dst)%8 == 0 {
		storeRow32(&values[0], &src[0], len(dst)/8, scale)
		return true
	}
	return false
}
