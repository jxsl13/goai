package realfft

import (
	"math"
	"math/cmplx"
)

// Rader's algorithm turns the nonzero indices of a prime-length DFT
// into a cyclic convolution of length n-1. Only select it when that
// length uses our small butterflies directly. Bound setup and index
// products to the cached image sizes.
func (p *cpuAxis) planRader() bool {
	n := p.size
	if n > 4096 || n < 11 || n%2 == 0 {
		return false
	}
	for i := 3; i*i <= n; i += 2 {
		if n%i == 0 {
			return false
		}
	}
	m := n - 1
	if !p.factor(m) {
		return false
	}
	// Find a stride whose successive products visit every nonzero
	// frequency exactly once. A shorter cycle returns to 1 early.
	order := make([]int, m)
	for stride := 2; stride < n; stride++ {
		j := 1
		for i := range order {
			order[i] = j
			j = j * stride % n
			if j == 1 {
				if i == m-1 {
					p.rader = order
				}
				break
			}
		}
		if p.rader != nil {
			break
		}
	}
	if p.rader == nil {
		return false
	}
	kernel := make([]complex128, m)
	for i, k := range order {
		kernel[i] = phase(-2 * math.Pi * float64(k) / float64(n))
	}
	p.kernel, _ = p.forward(kernel, make([]complex128, m))
	// Fold the unnormalized inverse's scale into the cached spectrum.
	// The nonzero roots of unity sum to exactly -1.
	scale := 1 / float64(m)
	p.kernel[0] = complex(-scale, 0)
	for i := 1; i < m; i++ {
		p.kernel[i] = speechScale(scale, p.kernel[i])
	}
	return true
}

func (p *cpuAxis) applyRader(input, work []complex128) []complex128 {
	n := p.size
	m := n - 1
	x := work[:n]
	first := input[0]
	// Reverse the input cycle so convolution output i contains the
	// product of each x[g^j] with the root at g^(i+j).
	src := work[n:][:m]
	src[0] = input[1]
	for i, k := range p.rader[1:] {
		src[m-1-i] = input[k]
	}
	src, dst := p.forward(src, x[:m])
	dc := first + src[0]
	conjugateProduct(src, p.kernel)
	src, _ = p.forward(src, dst)
	// Two identical sequences of Stockham passes always end in
	// the gather buffer, leaving the input free for the scatter.
	x[0] = dc
	for i, k := range p.rader {
		x[k] = first + cmplx.Conj(src[i])
	}
	return x
}
