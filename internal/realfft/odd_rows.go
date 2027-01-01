package realfft

// Two real rows share a complex transform. The conjugate symmetry
// of their spectra separates the result. Pair indices are local to
// each plane and independent of how workers split the batch.
func rowGroup(group, height, groups int) (int, bool) {
	if groups == height {
		return group, false
	}
	if height%2 == 0 {
		return 2 * group, true
	}
	// Every preceding plane has one unpaired tail row.
	return 2*group - group/groups, group%groups != groups-1
}

func oddForward[T float32 | float64](src []T, dst, work []complex128, p *cpuAxis, stride, step int) {
	n := p.size
	a, b := src[:n], src[n:2*n]
	for j, v := range a {
		work[j] = complex(float64(v), float64(b[j]))
	}
	z := p.apply(work)
	dst[0] = complex(real(z[0]), 0)
	dst[step] = complex(imag(z[0]), 0)
	for j := 1; j <= n/2; j++ {
		u, v := z[j], z[n-j]
		// Halve before adding to avoid doubling a large finite bin.
		ur, ui, vr, vi := real(u)*.5, imag(u)*.5, real(v)*.5, imag(v)*.5
		dst[j*stride] = complex(ur+vr, ui-vi)
		dst[j*stride+step] = complex(ui+vi, vr-ur)
	}
}

// After the column pass each half spectrum describes the conjugated
// row transform. Fill both halves of A+iB and recover the two real
// rows from the real and imaginary parts of one forward transform.
func oddInverse[T float32 | float64](src, work []complex128, dst []T, p *cpuAxis, scale float64) {
	n := p.size
	half := n/2 + 1
	a, b := src[:half], src[half:2*half]
	work[0] = complex(real(a[0]), real(b[0]))
	for j := 1; j < half; j++ {
		u, v := a[j], b[j]
		work[j] = complex(real(u)-imag(v), imag(u)+real(v))
		work[n-j] = complex(real(u)+imag(v), real(v)-imag(u))
	}
	x, y := dst[:n], dst[n:2*n]
	for j, v := range p.apply(work) {
		x[j], y[j] = T(real(v)*scale), T(imag(v)*scale)
	}
}
