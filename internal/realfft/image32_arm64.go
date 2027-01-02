//go:build !purego

package realfft

import (
	"math"
	"sync"
	"sync/atomic"
)

// The first radix-four pass leaves a multiple of four positions for
// every subsequent butterfly. Use 32-bit lanes only on smooth image
// axes and normal-range float32 data. Other shapes and scales use the
// existing complex128 path.
type imageAxis32 struct {
	n         int
	stages    []imageStage32
	rotations []complex64
}

type imageStage32 struct {
	radix, width int
	roots        []float32
}

const imageAxisLimit = 2048

var imagePlans32 [imageAxisLimit + 1]atomic.Pointer[imageAxis32]

func axis32(n int) *imageAxis32 {
	if n < 16 || n > imageAxisLimit || n%4 != 0 {
		return nil
	}
	if p := imagePlans32[n].Load(); p != nil {
		return p
	}
	rest := n / 4
	for _, r := range [...]int{2, 3, 5, 7} {
		for rest%r == 0 {
			rest /= r
		}
	}
	if rest != 1 {
		return nil
	}
	p := &imageAxis32{n: n, rotations: make([]complex64, n/2+1)}
	for k := range p.rotations {
		p.rotations[k] = complex64(phase(-math.Pi * float64(k) / float64(n)))
	}
	p.rotations[n/2] = complex(0, -1)
	width := 4
	for _, r := range [...]int{4, 3, 5, 7, 2} {
		for (n/width)%r == 0 {
			s := imageStage32{radix: r, width: width, roots: make([]float32, 2*width*(r-1))}
			for j := 1; j < r; j++ {
				for k := range width {
					at := (j-1)*width + k
					if r == 5 {
						at = (k/4)*16 + (j-1)*4 + k%4
					}
					z := complex64(phase(-2 * math.Pi * float64(j*k) / float64(r*width)))
					lane := (at/4)*8 + at%4
					s.roots[lane], s.roots[lane+4] = real(z), imag(z)
				}
			}
			p.stages = append(p.stages, s)
			width *= r
		}
	}
	imagePlans32[n].CompareAndSwap(nil, p)
	return imagePlans32[n].Load()
}

var imageSevenFactors = [6]float32{sevenC1, sevenC2, sevenC3, sevenS1, sevenS2, sevenS3}

//go:noescape
func imageSeven32(dst, src, roots *float32, factors *[6]float32, width, stride int)

var imageFactors32 = [4]float32{speechC1, speechC2, speechS1, speechS2}

//go:noescape
func imageTwo32(dst, src *float32, roots *float32, width int)

//go:noescape
func imageThree32(dst, src *float32, roots *float32, third, width int, sine float32)

//go:noescape
func imageFour32(dst, src *float32, roots *float32, quarter, width int)

//go:noescape
func imageFive32(dst, src *float32, roots *float32, factors *[4]float32, width, stride int)

//go:noescape
func imageStart32(a, b, src *float32, quarter, stride, step, count int, conjugate uint64)

//go:noescape
func imageSplit32(dst, src *float32, roots *complex64, n int, scale float32)

//go:noescape
func imageStore32(dst, src *float32, n int, scale float32)

//go:noescape
func imageColumns32(dst *float32, src *[4][]float32, stride, height int, scale float32)

//go:noescape
func imageSafe32(src *float32, count int) bool

// Scratch and roots group four real lanes followed by four imaginary
// lanes. Only the last stage interleaves them for the caller.
func (p *imageAxis32) finish(src, dst []float32) ([]float32, []float32) {
	for _, s := range p.stages {
		switch s.radix {
		case 2:
			imageTwo32(&dst[0], &src[0], &s.roots[0], s.width)
		case 3:
			imageThree32(&dst[0], &src[0], &s.roots[0], p.n/3, s.width, .8660254037844386)
		case 4:
			imageFour32(&dst[0], &src[0], &s.roots[0], p.n/4, s.width)
		case 7:
			for i := 0; i < p.n/7; i += s.width {
				imageSeven32(&dst[14*i], &src[2*i], &s.roots[0], &imageSevenFactors, s.width, p.n/7)
			}
		case 5:
			for i := 0; i < p.n/5; i += s.width {
				imageFive32(&dst[10*i], &src[2*i], &s.roots[0], &imageFactors32, s.width, p.n/5)
			}
		}
		src, dst = dst, src
	}
	return src, dst
}

func (p *imageAxis32) row(input, a, b []float32) []float32 {
	imageStart32(&a[0], &a[8], &input[0], 2*p.n, 16, 64, p.n/8, 0)
	if p.n%8 != 0 {
		// The last pair overlaps one butterfly so both loads stay
		// inside each quarter, even for an odd quarter length.
		k := p.n/4 - 2
		imageStart32(&a[8*k], &a[8*k+8], &input[2*k], 2*p.n, 16, 64, 1, 0)
	}
	result, _ := p.finish(a, b)
	return result
}

func (p *imageAxis32) split(dst, src []float32, inverse bool) {
	n := p.n
	scale := float32(.5)
	a, b := src[0], src[1]
	if inverse {
		dst[0], dst[1] = a+b, b-a
		scale = 1
	} else {
		dst[0], dst[1] = a+b, 0
		dst[2*n], dst[2*n+1] = a-b, 0
	}
	imageSplit32(&dst[0], &src[0], &p.rotations[0], n, scale)
}

var imageScratch32 = sync.Pool{New: func() any { return new([]float32) }}

func imageBuffer32(n int) *[]float32 {
	b := imageScratch32.Get().(*[]float32)
	if cap(*b) < n {
		*b = make([]float32, n)
	}
	return b
}

func image32(g Geometry, input, output []float32, par bool) bool {
	h, w := g.Height, g.Width
	if w%16 != 0 || h%8 != 0 || w < 128 || h < 64 || w*h < 32768 {
		return patch32(g, input, output, par)
	}
	rows, cols := axis32(w/2), axis32(h)
	if rows == nil || cols == nil {
		return false
	}
	// A contiguous tensor view may have a larger backing allocation.
	// Both logical lengths are multiples of 16 for these axis plans.
	input = input[:g.Input.Numel()]
	var bad atomic.Bool
	scale := float32(g.Scale())
	stride := w + 2
	// The output serves as intermediate storage in both directions.
	// Inverse rows only need the real parts at DC and Nyquist. Pack
	// those two values into the first complex slot of a width-w row.
	if g.Inverse {
		stride = w
	}
	row := fftPass{g.Planes * h, w, 0, func(lo, hi int) {
		if bad.Load() {
			return
		}
		if !g.Inverse && !imageSafe32(&input[lo*w], (hi-lo)*w) {
			bad.Store(true)
			return
		}
		buf := imageBuffer32(2 * w)
		defer imageScratch32.Put(buf)
		a, b := (*buf)[:w], (*buf)[w:2*w]
		for i := lo; i < hi; i++ {
			spectrum := output[i*stride:][:stride]
			if g.Inverse {
				rows.split(a, spectrum, true)
				v := rows.row(a, b, a)
				imageStore32(&output[i*w], &v[0], w, scale)
			} else {
				v := rows.row(input[i*w:][:w], a, b)
				rows.split(spectrum, v, false)
			}
		}
	}}
	if g.Inverse {
		runPasses(par, cols.columns(g, input, output, 1, &bad), row)
	} else {
		runPasses(par, row, cols.columns(g, output, output, scale, &bad))
	}
	return !bad.Load()
}

func (p *imageAxis32) columns(g Geometry, input, output []float32, scale float32, bad *atomic.Bool) fftPass {
	h, stride := p.n, g.Width+2
	groups := g.Width/8 + 1
	var sign uint64
	if g.Inverse {
		sign = 1 << 63
		groups--
	}
	return fftPass{g.Planes * groups, 4 * h, 0, func(lo, hi int) {
		if bad.Load() {
			return
		}
		if g.Inverse {
			// Check all packed scalars once in contiguous spans, including
			// the extra pair per row in the last group of each plane.
			a := lo*(h/2) + (lo/groups)*(h/8)
			z := hi*(h/2) + (hi/groups)*(h/8)
			if !imageSafe32(&input[a*16], (z-a)*16) {
				bad.Store(true)
				return
			}
		}
		buf := imageBuffer32(10 * h)
		defer imageScratch32.Put(buf)
		var block [4][]float32
		for i := range block {
			block[i] = (*buf)[2*h*i:][:2*h]
		}
		spare := (*buf)[8*h : 10*h]
		for group := lo; group < hi; group++ {
			x := group % groups
			off := group/groups*h*stride + 8*x
			if !g.Inverse && x == groups-1 {
				p.boundary(input[off:], output[off:], stride, stride, scale, false, block[0], spare)
				continue
			}
			for j := 0; j < 4; j += 2 {
				imageStart32(&block[j][0], &block[j+1][0], &input[off+2*j], h*stride, 4*stride, 32, h/4, sign)
			}
			for j := range block {
				block[j], spare = p.finish(block[j], spare)
			}
			if g.Inverse {
				start := group / groups * h * g.Width
				imageColumns32(&output[start+8*x], &block, g.Width, h, scale)
				if x == 0 {
					// The same worker owns both endpoints, so no other
					// column store can race with the packed Nyquist value.
					p.boundary(input[off+g.Width:], output[start+1:], stride, g.Width, 1, true, block[0], spare)
				}
			} else {
				imageColumns32(&output[off], &block, stride, h, scale)
			}
		}
	}}
}

// Transform the last half-spectrum column, outside the four-column blocks.
func (p *imageAxis32) boundary(src, dst []float32, inStride, outStride int, scale float32, inverse bool, block, spare []float32) {
	for j := range p.n {
		k := inStride * j
		v := src[k+1]
		if inverse {
			v = -v
		}
		spare[2*j], spare[2*j+1] = src[k], v
	}
	v := p.row(spare, block, spare)
	for j := range p.n {
		dst[j*outStride] = v[2*j] * scale
		if !inverse {
			dst[j*outStride+1] = v[2*j+1] * scale
		}
	}
}
