package realfft

import (
	"math"
	"math/bits"
	"math/cmplx"
	"sync"
)

// Plan is immutable radix-two FFT metadata, with a Bluestein convolution
// for lengths that are not powers of two.
type Plan struct {
	size, work int
	roots      []complex128
	reverse    []int
	chirp      []complex128
	kernel     []complex128
	gpuOnce    sync.Once
	gpu        []float32
}

var planCache struct {
	sync.Mutex
	slots [8]*Plan
	next  int
}

// AxisPlan returns a reusable plan. Keep the frequently used image sizes
// cached and leave large one-off transforms to the caller's lifetime.
func AxisPlan(size int) *Plan {
	if size <= 4096 {
		planCache.Lock()
		defer planCache.Unlock()
		for _, p := range planCache.slots {
			if p != nil && p.size == size {
				return p
			}
		}
		p := newPlan(size)
		planCache.slots[planCache.next] = p
		planCache.next = (planCache.next + 1) % len(planCache.slots)
		return p
	}
	return newPlan(size)
}

func newPlan(size int) *Plan {
	work := size
	if size&(size-1) != 0 {
		work = 1 << bits.Len(uint(2*size-2))
	}
	p := &Plan{size: size, work: work, roots: make([]complex128, work/2), reverse: make([]int, work)}
	for i := range p.roots {
		p.roots[i] = phase(-2 * math.Pi * float64(i) / float64(work))
	}
	shift := bits.UintSize - bits.TrailingZeros(uint(work))
	for i := range p.reverse {
		p.reverse[i] = int(bits.Reverse(uint(i)) >> shift)
	}
	if work != size {
		p.chirp = make([]complex128, size)
		p.kernel = make([]complex128, work)
		var square uint64
		for i := range size {
			p.chirp[i] = phase(-math.Pi * float64(square) / float64(size))
			p.kernel[i] = cmplx.Conj(p.chirp[i])
			if i != 0 {
				p.kernel[work-i] = p.kernel[i]
			}
			square = (square + 2*uint64(i) + 1) % (2 * uint64(size))
		}
		p.radix(p.kernel, false)
	}
	return p
}

func phase(angle float64) complex128 {
	s, c := math.Sincos(angle)
	return complex(c, s)
}

// WorkSize is the number of complex values needed by the FFT.
func (p *Plan) WorkSize() int { return p.work }

// GPUData packs roots, chirp and convolution spectrum into complex F32 pairs.
func (p *Plan) GPUData() []float32 {
	p.gpuOnce.Do(func() {
		p.gpu = make([]float32, 0, 2*(len(p.roots)+len(p.chirp)+len(p.kernel)))
		for _, values := range [][]complex128{p.roots, p.chirp, p.kernel} {
			for _, v := range values {
				p.gpu = append(p.gpu, float32(real(v)), float32(imag(v)))
			}
		}
		// Vulkan storage buffers must have a nonzero length.
		if len(p.gpu) == 0 {
			p.gpu = []float32{1, 0}
		}
	})
	return p.gpu
}

// Apply transforms the first size values of work in place without normalization.
func (p *Plan) Apply(work []complex128, inverse bool) {
	if p.size == p.work {
		p.radix(work, inverse)
		return
	}
	for i, chirp := range p.chirp {
		v := work[i]
		if inverse {
			v = cmplx.Conj(v)
		}
		work[i] = v * chirp
	}
	clear(work[p.size:])
	p.radix(work, false)
	for i, v := range p.kernel {
		work[i] *= v
	}
	p.radix(work, true)
	scale := complex(1/float64(p.work), 0)
	for i, chirp := range p.chirp {
		v := work[i] * chirp * scale
		if inverse {
			v = cmplx.Conj(v)
		}
		work[i] = v
	}
}

func (p *Plan) radix(v []complex128, inverse bool) {
	for i, j := range p.reverse {
		if j > i {
			v[i], v[j] = v[j], v[i]
		}
	}
	for span := 2; span <= p.work; span *= 2 {
		half, step := span/2, p.work/span
		for base := 0; base < p.work; base += span {
			for j := range half {
				w := p.roots[j*step]
				if inverse {
					w = cmplx.Conj(w)
				}
				a, b := v[base+j], w*v[base+j+half]
				v[base+j], v[base+j+half] = a+b, a-b
			}
		}
	}
}
