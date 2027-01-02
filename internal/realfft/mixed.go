package realfft

import (
	"math"
	"math/bits"
	"math/cmplx"
	"sync"
)

// CPU axes use Stockham passes when every factor has a small butterfly.
// Other lengths use Rader or Bluestein convolution on a supported grid. Vulkan
// keeps its own power-of-two convolution layout in Plan.
type cpuAxis struct {
	size, work    int
	stages        []fftStage
	chirp, kernel []complex128
	rader         []int
	rotations     []complex128
}

type fftStage struct {
	stageData
	radix, width int
	roots        []complex128
}

var cpuCache struct {
	sync.Mutex
	slots [16]*cpuAxis
	next  int
}

func cpuPlan(n int) *cpuAxis {
	if n > 4096 {
		return newCPUAxis(n)
	}
	cpuCache.Lock()
	for _, p := range cpuCache.slots {
		if p != nil && p.size == n {
			cpuCache.Unlock()
			return p
		}
	}
	cpuCache.Unlock()
	p := newCPUAxis(n)
	cpuCache.Lock()
	defer cpuCache.Unlock()
	cpuCache.slots[cpuCache.next] = p
	cpuCache.next = (cpuCache.next + 1) % len(cpuCache.slots)
	return p
}

func newCPUAxis(n int) *cpuAxis {
	if n < 1 {
		panic("realfft: invalid CPU axis length")
	}
	p := &cpuAxis{size: n, work: 2 * n, rotations: make([]complex128, n)}
	// Recover the real transform of length 2*n from n complex pairs.
	for k := range p.rotations {
		p.rotations[k] = phase(-math.Pi * float64(k) / float64(n))
	}
	if !p.factor(n) {
		if p.planRader() {
			return p
		}
		// A cyclic convolution of at least 2*n-1 samples contains every
		// needed lag. Round up to a smooth length rather than doubling it.
		length := smoothLength(2*n - 1)
		if !p.factor(length) {
			panic("realfft: invalid convolution length")
		}
		p.work = length * 2
		p.chirp = make([]complex128, n)
		spectrum := make([]complex128, length)
		var square uint64
		for i := range n {
			p.chirp[i] = phase(-math.Pi * float64(square) / float64(n))
			spectrum[i] = cmplx.Conj(p.chirp[i])
			if i != 0 {
				spectrum[length-i] = spectrum[i]
			}
			square = (square + 2*uint64(i) + 1) % (2 * uint64(n))
		}
		p.kernel, _ = p.forward(spectrum, make([]complex128, length))
	}
	return p
}

// Enumerate powers of the odd radices and round up the remaining
// quotient to a power of two. This avoids scanning every integer up
// to the next smooth length for large prime axes.
func smoothLength(n int) int {
	best := 1 << bits.Len(uint(n-1))
	for a := 1; a < best; a *= 7 {
		for b := a; b < best; b *= 5 {
			for c := b; c < best; c *= 3 {
				best = min(best, c<<bits.Len(uint((n-1)/c)))
			}
		}
	}
	return best
}

func (p *cpuAxis) factor(n int) bool {
	p.stages = p.stages[:0]
	rest := n
	for _, r := range [...]int{4, 3, 5, 7, 2} {
		for rest%r == 0 {
			width := n / rest
			rest /= r
			p.stages = append(p.stages, fftStage{radix: r, width: width})
		}
	}
	if rest != 1 {
		return false
	}
	for i := range p.stages {
		s := &p.stages[i]
		s.roots = make([]complex128, s.width*(s.radix-1))
		if s.pairRoots() {
			continue
		}
		for j := 1; j < s.radix; j++ {
			for k := range s.width {
				s.roots[(j-1)*s.width+k] = phase(-2 * math.Pi * float64(j*k) / float64(s.radix*s.width))
			}
		}
		s.prepare()
	}
	return true
}

// Each stage reads radix equally spaced subsequences, writing adjacent
// groups in the next stage's order. Return the final buffer directly so
// neither a digit reversal nor a final copy is needed.
func (p *cpuAxis) apply(work []complex128) []complex128 {
	if p.rader != nil {
		return p.applyRader(work[:p.size], work)
	}
	length := p.work / 2
	src, dst := work[:length], work[length:p.work]
	if p.chirp != nil {
		for i, c := range p.chirp {
			src[i] *= c
		}
		clear(src[p.size:])
		src, dst = p.forward(src, dst)
		conjugateProduct(src, p.kernel)
		src, _ = p.forward(src, dst)
		scale := 1 / float64(length)
		for i, c := range p.chirp {
			src[i] = speechScale(scale, cmplx.Conj(src[i])*c)
		}
		src = src[:p.size]
	} else {
		src, _ = p.forward(src, dst)
	}
	return src
}

func (p *cpuAxis) forward(src, dst []complex128) ([]complex128, []complex128) {
	return runStages(p.stages, src, dst)
}

// The first radix-four pass may already have run during input conversion.
func runStages(stages []fftStage, src, dst []complex128) ([]complex128, []complex128) {
	packed := false
	for i := range stages {
		s := &stages[i]
		switch s.radix {
		case 2:
			s.two(dst, src, packed)
		case 3:
			s.three(dst, src)
		case 4:
			// The first stage and fused input conversions emit ordinary
			// complex values. Subsequent radix-four stages can pass pairs
			// of real lanes followed by pairs of imaginary lanes.
			pack := s.width > 1 && i+1 < len(stages) && (stages[i+1].radix == 4 || stages[i+1].radix == 2)
			s.four(dst, src, packed, pack)
			packed = pack
		case 5:
			s.five(dst, src)
		case 7:
			s.seven(dst, src)
		}
		src, dst = dst, src
	}
	return src, dst
}

func (s *fftStage) scalarTwo(dst, src []complex128) {
	// A remaining factor of two is always the last stage.
	n := s.width
	for k, w := range s.roots {
		a, b := src[k], src[n+k]*w
		dst[k], dst[n+k] = a+b, a-b
	}
}

// Slice each input, rotation and output stream once per group. This
// keeps bounds checks out of the portable butterfly loops.
func (s *fftStage) scalarThree(dst, src []complex128) {
	n, m := len(src)/3, s.width
	if m == 1 {
		for i := range n {
			a, b, c := src[i], src[n+i], src[2*n+i]
			sum := b + c
			u := a - speechScale(.5, sum)
			v := speechRotate(.8660254037844386, b-c)
			*(*[3]complex128)(dst[3*i:]) = [3]complex128{a + sum, u - v, u + v}
		}
		return
	}
	w1 := s.roots[:m]
	w2 := s.roots[m : 2*m]
	for i := 0; i < n; i += m {
		ar := src[i:][:m]
		br := src[n+i:][:m]
		cr := src[2*n+i:][:m]
		out0 := dst[3*i:][:m]
		out1 := dst[3*i+m:][:m]
		out2 := dst[3*i+2*m:][:m]
		for k := range m {
			a, b, c := ar[k], br[k]*w1[k], cr[k]*w2[k]
			sum := b + c
			u := a - speechScale(.5, sum)
			v := speechRotate(.8660254037844386, b-c)
			out0[k], out1[k], out2[k] = a+sum, u-v, u+v
		}
	}
}

func (s *fftStage) scalarFour(dst, src []complex128) {
	n, m := len(src)/4, s.width
	if m == 1 {
		for i := range n {
			a, b, c, d := src[i], src[n+i], src[2*n+i], src[3*n+i]
			u, v := a+c, a-c
			x, y := b+d, b-d
			t := complex(imag(y), -real(y))
			*(*[4]complex128)(dst[4*i:]) = [4]complex128{u + x, v + t, u - x, v - t}
		}
		return
	}
	w1 := s.roots[:m]
	w2 := s.roots[m : 2*m]
	w3 := s.roots[2*m : 3*m]
	for i := 0; i < n; i += m {
		ar := src[i:][:m]
		br := src[n+i:][:m]
		cr := src[2*n+i:][:m]
		dr := src[3*n+i:][:m]
		out0 := dst[4*i:][:m]
		out1 := dst[4*i+m:][:m]
		out2 := dst[4*i+2*m:][:m]
		out3 := dst[4*i+3*m:][:m]
		for k := range m {
			a, b, c, d := ar[k], br[k]*w1[k], cr[k]*w2[k], dr[k]*w3[k]
			u, v := a+c, a-c
			x, y := b+d, b-d
			t := complex(imag(y), -real(y))
			out0[k], out1[k], out2[k], out3[k] = u+x, v+t, u-x, v-t
		}
	}
}

// fiveZero handles the unrotated first bin of a radix-five stage.
func fiveZero(dst, src []complex128, m, n int) {
	a, b, c, d, e := src[0], src[n], src[2*n], src[3*n], src[4*n]
	sum1, sum2 := b+e, c+d
	diff1, diff2 := b-e, c-d
	u, v := a+speechScale(speechC1, sum1)+speechScale(speechC2, sum2), speechRotate(speechS1, diff1)+speechRotate(speechS2, diff2)
	x, y := a+speechScale(speechC2, sum1)+speechScale(speechC1, sum2), speechRotate(speechS2, diff1)-speechRotate(speechS1, diff2)
	dst[0] = a + sum1 + sum2
	dst[m], dst[4*m] = u-v, u+v
	dst[2*m], dst[3*m] = x-y, x+y
}

func (s *fftStage) scalarFive(dst, src []complex128) {
	n, m := len(src)/5, s.width
	if m == 1 {
		for i := range n {
			fiveZero(dst[5*i:], src[i:], m, n)
		}
		return
	}
	w1 := s.roots[:m]
	w2 := s.roots[m : 2*m]
	w3 := s.roots[2*m : 3*m]
	w4 := s.roots[3*m : 4*m]
	for i := 0; i < n; i += m {
		ar := src[i:][:m]
		br := src[n+i:][:m]
		cr := src[2*n+i:][:m]
		dr := src[3*n+i:][:m]
		er := src[4*n+i:][:m]
		out0 := dst[5*i:][:m]
		out1 := dst[5*i+m:][:m]
		out2 := dst[5*i+2*m:][:m]
		out3 := dst[5*i+3*m:][:m]
		out4 := dst[5*i+4*m:][:m]
		for k := range m {
			a, b, c, d, e := ar[k], br[k]*w1[k], cr[k]*w2[k], dr[k]*w3[k], er[k]*w4[k]
			sum1, sum2 := b+e, c+d
			diff1, diff2 := b-e, c-d
			u, v := a+speechScale(speechC1, sum1)+speechScale(speechC2, sum2), speechRotate(speechS1, diff1)+speechRotate(speechS2, diff2)
			x, y := a+speechScale(speechC2, sum1)+speechScale(speechC1, sum2), speechRotate(speechS2, diff1)-speechRotate(speechS1, diff2)
			out0[k] = a + sum1 + sum2
			out1[k], out4[k] = u-v, u+v
			out2[k], out3[k] = x-y, x+y
		}
	}
}

// Cosines and sines of 2*pi*j/7, j=1,2,3.
const (
	sevenC1 = .6234898018587335
	sevenC2 = -.2225209339563144
	sevenC3 = -.9009688679024191
	sevenS1 = .7818314824680298
	sevenS2 = .9749279121818236
	sevenS3 = .4338837391175581
)

func (s *fftStage) scalarSeven(dst, src []complex128) {
	n, m := len(src)/7, s.width
	for i := 0; i < n; i += m {
		for k := range m {
			j, out := i+k, 7*i+k
			a, b := src[j], src[n+j]*s.roots[k]
			c, d := src[2*n+j]*s.roots[m+k], src[3*n+j]*s.roots[2*m+k]
			e, f := src[4*n+j]*s.roots[3*m+k], src[5*n+j]*s.roots[4*m+k]
			g := src[6*n+j] * s.roots[5*m+k]
			x, y, z := b+g, c+f, d+e
			p, q, r := b-g, c-f, d-e
			u := a + speechScale(sevenC1, x) + speechScale(sevenC2, y) + speechScale(sevenC3, z)
			v := speechRotate(sevenS1, p) + speechRotate(sevenS2, q) + speechRotate(sevenS3, r)
			u2 := a + speechScale(sevenC2, x) + speechScale(sevenC3, y) + speechScale(sevenC1, z)
			v2 := speechRotate(sevenS2, p) - speechRotate(sevenS3, q) - speechRotate(sevenS1, r)
			u3 := a + speechScale(sevenC3, x) + speechScale(sevenC1, y) + speechScale(sevenC2, z)
			v3 := speechRotate(sevenS3, p) - speechRotate(sevenS1, q) + speechRotate(sevenS2, r)
			dst[out] = a + x + y + z
			dst[out+m], dst[out+6*m] = u-v, u+v
			dst[out+2*m], dst[out+5*m] = u2-v2, u2+v2
			dst[out+3*m], dst[out+4*m] = u3-v3, u3+v3
		}
	}
}

func conjugateProduct(src, kernel []complex128) {
	for i := conjugatePrefix(src, kernel); i < len(kernel); i++ {
		src[i] = cmplx.Conj(src[i] * kernel[i])
	}
}
