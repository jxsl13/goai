//go:build !purego

package realfft

import "math"

type stageData struct{ pairs []fivePair }

// Radix-four stages after the first have even width. Build the three
// rotations of each pair in load order without a second allocation.
func (s *fftStage) pairRoots() bool {
	if s.radix != 4 || s.width == 1 {
		return false
	}
	for k := 0; k < s.width; k += 2 {
		for j := 1; j < 4; j++ {
			a := phase(-2 * math.Pi * float64(j*k) / float64(4*s.width))
			b := phase(-2 * math.Pi * float64(j*(k+1)) / float64(4*s.width))
			at := 3*k + 2*(j-1)
			s.roots[at] = complex(real(a), real(b))
			s.roots[at+1] = complex(imag(a), imag(b))
		}
	}
	return true
}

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

//go:noescape
func twoUnpack(dst, src, roots *complex128, width int)

func (s *fftStage) two(dst, src []complex128, packed bool) {
	if packed {
		twoUnpack(&dst[0], &src[0], &s.roots[0], s.width)
		return
	}
	twoPairs(&dst[0], &src[0], &s.roots[0], s.width)
}

//go:noescape
func threePairs(dst, src, roots *complex128, third, width int, sine float64)

func (s *fftStage) three(dst, src []complex128) {
	threePairs(&dst[0], &src[0], &s.roots[0], len(src)/3, s.width, .8660254037844386)
}

//go:noescape
func splitBins(dst, lo, hi, roots *complex128, stride, count int, scale float64)

//go:noescape
func splitContiguous(dst, src, roots *complex128, n int, scale float64)

// Forward and conjugated inverse recombination differ only in scale.
// Skip DC and leave any unmatched bin to the scalar loop.
func splitPairs(dst []complex128, stride int, src, roots []complex128, scale float64) int {
	n := len(roots)
	if stride == 1 && n >= 128 && n%4 == 0 {
		splitContiguous(&dst[0], &src[0], &roots[0], n, scale)
		// Leave the final bin to the existing scalar expression so
		// its multiply-add order is identical to the strided path.
		return n - 1
	}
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
