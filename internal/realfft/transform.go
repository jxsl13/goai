package realfft

import (
	"math"
	"math/cmplx"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Transform runs the scalar or parallel CPU FFT, using packed complex scratch
// between the two separable passes.
func Transform(dev tensor.Device, g Geometry, parallelize bool) *tensor.Tensor {
	out := tensor.NewOn(dev, g.Input.Dtype(), g.Output)
	if g.Planes == 0 {
		return out
	}
	x := g.Input.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		transform(g, x.Storage().F32(), out.Storage().F32(), parallelize)
	case tensor.F64:
		transform(g, x.Storage().F64(), out.Storage().F64(), parallelize)
	}
	return out
}

func transform[T float32 | float64](g Geometry, input, output []T, parallelize bool) {
	h, w, half := g.Height, g.Width, g.Width/2+1
	temp := make([]complex128, g.Planes*h*half)
	var rows *Plan
	var rotations []complex128
	if w%2 == 0 {
		rows = AxisPlan(w / 2)
		if w&(w-1) == 0 {
			rotations = AxisPlan(w).roots
		} else {
			rotations = make([]complex128, w/2)
			for k := range rotations {
				rotations[k] = phase(-2 * math.Pi * float64(k) / float64(w))
			}
		}
	} else {
		rows = AxisPlan(w)
	}
	cols := AxisPlan(h)
	scale := g.Scale()
	if g.Inverse {
		run(parallelize, g.Planes*half, h, func(lo, hi int) {
			work := make([]complex128, cols.WorkSize())
			for i := lo; i < hi; i++ {
				plane, x := i/half, i%half
				for y := range h {
					at := 2 * ((plane*h+y)*half + x)
					work[y] = complex(float64(input[at]), float64(input[at+1]))
				}
				cols.Apply(work, true)
				for y := range h {
					temp[(plane*h+y)*half+x] = work[y]
				}
			}
		})
		run(parallelize, g.Planes*h, w, func(lo, hi int) {
			work := make([]complex128, rows.WorkSize())
			for i := lo; i < hi; i++ {
				spectrum := temp[i*half:][:half]
				if rotations != nil {
					unpackHalfRow(work, spectrum, rotations)
				} else {
					copy(work[:half], spectrum)
					work[0] = complex(real(work[0]), 0)
					for x := half; x < w; x++ {
						work[x] = cmplx.Conj(work[w-x])
					}
				}
				rows.Apply(work, true)
				dst := output[i*w:][:w]
				if rotations != nil {
					for j, v := range work[:w/2] {
						dst[2*j], dst[2*j+1] = T(real(v)*scale), T(imag(v)*scale)
					}
				} else {
					for x := range dst {
						dst[x] = T(real(work[x]) * scale)
					}
				}
			}
		})
		return
	}
	run(parallelize, g.Planes*h, w, func(lo, hi int) {
		work := make([]complex128, rows.WorkSize())
		for i := lo; i < hi; i++ {
			plane, y := i/h, i%h
			row := input[i*w:][:w]
			dst := temp[plane*half*h+y:]
			if rotations != nil {
				for k := range w / 2 {
					work[k] = complex(float64(row[2*k]), float64(row[2*k+1]))
				}
				rows.Apply(work, false)
				packHalfRow(dst, h, work, rotations)
			} else {
				for x, v := range row {
					work[x] = complex(float64(v), 0)
				}
				rows.Apply(work, false)
				for x := range half {
					dst[x*h] = work[x]
				}
			}
		}
	})
	run(parallelize, g.Planes*half, h, func(lo, hi int) {
		work := make([]complex128, cols.WorkSize())
		for i := lo; i < hi; i++ {
			plane, x := i/half, i%half
			copy(work[:h], temp[i*h:][:h])
			cols.Apply(work, false)
			for y := range h {
				v := work[y]
				at := 2 * ((plane*h+y)*half + x)
				output[at], output[at+1] = T(real(v)*scale), T(imag(v)*scale)
			}
		}
	})
}

// A complex transform of the pairs (even sample, odd sample) has half
// the real width. Separate the two spectra and phase-shift the odd samples.
func packHalfRow(dst []complex128, stride int, work, rotations []complex128) {
	n := len(rotations)
	a, b := real(work[0]), imag(work[0])
	dst[0], dst[n*stride] = complex(a+b, 0), complex(a-b, 0)
	for k := 1; k < n; k++ {
		z, mirror := work[k], cmplx.Conj(work[n-k])
		delta := z - mirror
		odd := complex(imag(delta), -real(delta))
		dst[k*stride] = (z + mirror + rotations[k]*odd) * 0.5
	}
}

// Recombine the even and odd spectra before the inverse. The paired
// transform has half the width, so write twice the complex coefficients
// to retain the normalization of a full unscaled inverse.
func unpackHalfRow(work, spectrum, rotations []complex128) {
	n := len(rotations)
	a, b := real(spectrum[0]), real(spectrum[n])
	work[0] = complex(a+b, a-b)
	for k := 1; k < n; k++ {
		z, mirror := spectrum[k], cmplx.Conj(spectrum[n-k])
		odd := (z - mirror) * cmplx.Conj(rotations[k])
		work[k] = z + mirror + complex(-imag(odd), real(odd))
	}
}

func run(enabled bool, count, length int, body func(lo, hi int)) {
	if enabled && count*length >= 4096 {
		parallel.Rows(count, body)
		return
	}
	body(0, count)
}
