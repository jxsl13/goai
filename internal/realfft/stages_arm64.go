//go:build !purego

package realfft

type stageData struct{ pairs []fivePair }

// The same radix-five kernel used by the speech FFT can process an
// arbitrary stage when the rotations are paired at plan creation.
func (s *fftStage) prepare() {
	if s.radix != 5 || s.width < 3 {
		return
	}
	s.pairs = make([]fivePair, s.width/2)
	for j := range 4 {
		for k := range 2 * len(s.pairs) {
			z := s.roots[j*s.width+k+s.width%2]
			s.pairs[k/2][j][0][k%2] = real(z)
			s.pairs[k/2][j][1][k%2] = imag(z)
		}
	}
	s.roots = nil
}

func (s *fftStage) five(dst, src []complex128) {
	if s.width == 1 {
		// The first stage has only unit roots and reads no pairs.
		fivePairs(&dst[0], &src[0], nil, &fiveFactors, 1, len(src)/5)
		return
	}
	if s.pairs == nil {
		s.scalarFive(dst, src)
		return
	}
	fivePairs(&dst[0], &src[0], &s.pairs[0], &fiveFactors, s.width, len(src)/5)
}

//go:noescape
func twoPairs(dst, src, roots *complex128, width int)

func (s *fftStage) two(dst, src []complex128) {
	twoPairs(&dst[0], &src[0], &s.roots[0], s.width)
}

//go:noescape
func threePairs(dst, src, roots *complex128, third, width int, sine float64)

func (s *fftStage) three(dst, src []complex128) {
	threePairs(&dst[0], &src[0], &s.roots[0], len(src)/3, s.width, .8660254037844386)
}

//go:noescape
func splitBins(dst, lo, hi, roots *complex128, stride, count int, scale float64)

// Forward and conjugated inverse recombination differ only in scale.
// Skip DC and leave any unmatched bin to the scalar loop.
func splitPairs(dst []complex128, stride int, src, roots []complex128, scale float64) int {
	n := len(roots)
	pairs := (n - 1) / 2
	if pairs < 1 {
		return 1
	}
	splitBins(&dst[stride], &src[1], &src[n-2], &roots[1], stride, pairs, scale)
	return 1 + 2*pairs
}

var sevenFactors = [6]float64{sevenC1, sevenC2, sevenC3, sevenS1, sevenS2, sevenS3}

//go:noescape
func sevenPairs(dst, src, roots *complex128, factors *[6]float64, width, stride int)

func (s *fftStage) seven(dst, src []complex128) {
	if s.width%2 != 0 {
		s.scalarSeven(dst, src)
		return
	}
	stride := len(src) / 7
	for i := 0; i < stride; i += s.width {
		sevenPairs(&dst[7*i], &src[i], &s.roots[0], &sevenFactors, s.width, stride)
	}
}

//go:noescape
func conjugateProduct4(src, kernel *complex128, groups int)

func conjugatePrefix(src, kernel []complex128) int {
	groups := min(len(src), len(kernel)) / 4
	if groups > 0 {
		conjugateProduct4(&src[0], &kernel[0], groups)
	}
	return 4 * groups
}

//go:noescape
func threeColumns(dst *[4][]complex128, src *complex128, packed *float64, stride, third int, sine float64)

func startThreeColumns[T float32 | float64](dst *[4][]complex128, temp []complex128, data []T, off, half, h int, inverse bool) bool {
	if !inverse {
		threeColumns(dst, &temp[off], nil, half, h/3, .8660254037844386)
		return true
	}
	if x, ok := any(data).([]float64); ok {
		threeColumns(dst, nil, &x[2*off], half, h/3, .8660254037844386)
		return true
	}
	return false
}

//go:noescape
func scatterColumns(dst *complex128, out *float64, src *[4][]complex128, stride, height int, scale float64)
