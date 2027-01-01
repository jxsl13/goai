package realfft

import (
	"math/cmplx"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Transform runs the scalar or parallel CPU FFT, using packed complex scratch
// between the two separable passes.
func Transform(dev tensor.Device, g Geometry, parallelize bool) *tensor.Tensor {
	out := tensor.NewOn(dev, g.Input.Dtype(), g.Output)
	TransformInto(out, g, parallelize)
	return out
}

// TransformInto writes to a validated contiguous offset-zero destination.
// The two-dimensional passes can overwrite overlapping input before
// reading its last row, including when a later range guard falls back.
func TransformInto(out *tensor.Tensor, g Geometry, parallelize bool) {
	if g.Planes == 0 {
		return
	}
	x := g.Input.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		dst := out.Storage().F32()[:out.Numel()]
		src := fftInput(x.Storage().F32()[:x.Numel()], dst)
		if !image32(g, src, dst, parallelize) {
			transform(g, src, dst, parallelize)
		}
	case tensor.F64:
		dst := out.Storage().F64()[:out.Numel()]
		src := fftInput(x.Storage().F64()[:x.Numel()], dst)
		transform(g, src, dst, parallelize)
	}
}

// Independently wrapped slices can alias even when their tensor
// storage objects differ. Compare only the logical elements, including
// the last element of each nonempty slice.
func fftInput[T float32 | float64](src, dst []T) []T {
	if uintptr(unsafe.Pointer(&src[0])) <= uintptr(unsafe.Pointer(&dst[len(dst)-1])) &&
		uintptr(unsafe.Pointer(&dst[0])) <= uintptr(unsafe.Pointer(&src[len(src)-1])) {
		return slices.Clone(src)
	}
	return src
}

type imagePlan struct {
	rows, cols *cpuAxis
	rotations  []complex128
	pitch      int
	blocked    bool
}

func transform[T float32 | float64](g Geometry, input, output []T, parallelize bool) {
	h, w, half := g.Height, g.Width, g.Width/2+1
	cols := cpuPlan(h)
	// Keep large images row-major for the four-column pass. Short
	// axes and convolution plans use less scratch one at a time.
	blocked := h >= 64 && h <= 4096 && half >= 32 && cols.kernel == nil
	// Pad transposed columns to avoid mapping all stores to the same cache sets.
	pitch := h
	if !blocked && !g.Inverse && h >= 128 && h%128 == 0 {
		pitch += 4
	}
	buffer, class := acquirePlane(g.Planes * pitch * half)
	defer releasePlane(buffer, class)
	temp := *buffer
	var rows *cpuAxis
	var rotations []complex128
	if w%2 == 0 {
		rows = cpuPlan(w / 2)
		rotations = rows.rotations
	} else {
		rows = cpuPlan(w)
	}
	plan := imagePlan{rows, cols, rotations, pitch, blocked}
	// For batches of small images keep both passes with the same worker.
	// This avoids a second dispatch and sharing cache lines between columns.
	if parallelize && parallel.Workers() > 1 && g.Planes >= 4 && h*w <= 16384 && g.Planes*h*w >= 4096 {
		in, out := h*w, 2*h*half
		if g.Inverse {
			in, out = out, in
		}
		parallel.Rows(g.Planes, func(lo, hi int) {
			part := g
			part.Planes = hi - lo
			transformBatch(part, input[lo*in:hi*in], output[lo*out:hi*out], temp[lo*pitch*half:hi*pitch*half], plan, false)
		})
		return
	}
	transformBatch(g, input, output, temp, plan, parallelize)
}

func transformBatch[T float32 | float64](g Geometry, input, output []T, temp []complex128, plan imagePlan, parallelize bool) {
	rows, cols, rotations := plan.rows, plan.cols, plan.rotations
	pitch, blocked := plan.pitch, plan.blocked
	h, w, half := g.Height, g.Width, g.Width/2+1
	scale := g.Scale()
	pair := rotations == nil && h >= 2 && w >= 11
	groups := h
	if pair {
		groups = (h + 1) / 2
	}
	if g.Inverse {
		// Carry the conjugated spectrum through both passes so the same
		// forward kernels serve both directions. Undo the sign on output
		// only for the imaginary lanes that hold odd samples.
		if blocked {
			columns4(g, cols, temp, input, scale, parallelize)
		} else {
			run(parallelize, g.Planes*half, h, func(lo, hi int) {
				if h == 1 {
					for i := lo; i < hi; i++ {
						temp[i] = complex(float64(input[2*i]), -float64(input[2*i+1]))
					}
					return
				}
				buf, slot := acquireWorker(cols.work)
				defer releaseWorker(buf, slot)
				work := (*buf)[:cols.work]
				for i := lo; i < hi; i++ {
					plane, x := i/half, i%half
					for y := range h {
						at := 2 * ((plane*h+y)*half + x)
						work[y] = complex(float64(input[at]), -float64(input[at+1]))
					}
					result := cols.apply(work)
					for y := range h {
						temp[(plane*h+y)*half+x] = result[y]
					}
				}
			})
		}
		run(parallelize, g.Planes*groups, w, func(lo, hi int) {
			buf, slot := acquireWorker(rows.work)
			defer releaseWorker(buf, slot)
			work := (*buf)[:rows.work]
			for group := lo; group < hi; group++ {
				i, paired := rowGroup(group, h, groups)
				if paired {
					oddInverse(temp[i*half:], work, output[i*w:], rows, scale)
					continue
				}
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
				result := rows.apply(work)
				dst := output[i*w:][:w]
				if rotations != nil {
					if storeRow(dst, result, scale) {
						continue
					}
					for j, v := range result[:w/2] {
						dst[2*j], dst[2*j+1] = T(real(v)*scale), T(-imag(v)*scale)
					}
				} else {
					for x := range dst {
						dst[x] = T(real(result[x]) * scale)
					}
				}
			}
		})
		return
	}
	stride := pitch
	if blocked {
		stride = 1
	}
	run(parallelize, g.Planes*groups, w, func(lo, hi int) {
		buf, slot := acquireWorker(rows.work)
		defer releaseWorker(buf, slot)
		work := (*buf)[:rows.work]
		for group := lo; group < hi; group++ {
			i, paired := rowGroup(group, h, groups)
			row := input[i*w:][:w]
			offset := i * half
			if !blocked {
				offset = (i/h)*half*pitch + i%h
			}
			dst := temp[offset:]
			if paired {
				step := 1
				if blocked {
					step = half
				}
				oddForward(input[i*w:], dst, work, rows, stride, step)
				continue
			}
			if rotations != nil {
				var result []complex128
				if w%8 == 0 && rows.kernel == nil {
					startRow(work, row)
					result, _ = runStages(rows.stages[1:], work[:w/2], work[w/2:w])
				} else {
					for k := range w / 2 {
						work[k] = complex(float64(row[2*k]), float64(row[2*k+1]))
					}
					result = rows.apply(work)
				}
				packHalfRow(dst, stride, result, rotations)
			} else {
				for x, v := range row {
					work[x] = complex(float64(v), 0)
				}
				result := rows.apply(work)
				for x := range half {
					dst[x*stride] = result[x]
				}
			}
		}
	})
	if blocked {
		columns4(g, cols, temp, output, scale, parallelize)
		return
	}
	run(parallelize, g.Planes*half, h, func(lo, hi int) {
		if h == 1 {
			for i := lo; i < hi; i++ {
				v := temp[i]
				output[2*i], output[2*i+1] = T(real(v)*scale), T(imag(v)*scale)
			}
			return
		}
		scratch := cols.work
		if cols.kernel == nil {
			scratch = h
		}
		buf, slot := acquireWorker(scratch)
		defer releaseWorker(buf, slot)
		work := (*buf)[:scratch]
		for i := lo; i < hi; i++ {
			plane, x := i/half, i%half
			col := temp[i*pitch:][:h]
			var result []complex128
			if cols.kernel == nil {
				result, _ = cols.forward(col, work)
			} else if cols.rader != nil {
				result = cols.applyRader(col, work)
			} else {
				copy(work[:h], col)
				result = cols.apply(work)
			}
			for y := range h {
				v := result[y]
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
	for k := splitPairs(dst, stride, work, rotations, .5); k < n; k++ {
		z, mirror := work[k], cmplx.Conj(work[n-k])
		delta := z - mirror
		odd := complex(imag(delta), -real(delta))
		dst[k*stride] = (z + mirror + rotations[k]*odd) * 0.5
	}
}

// Recombine the conjugated even and odd spectra before the inverse. The paired
// transform has half the width, so write twice the complex coefficients
// to retain the normalization of a full unscaled inverse.
func unpackHalfRow(work, spectrum, rotations []complex128) {
	n := len(rotations)
	a, b := real(spectrum[0]), real(spectrum[n])
	work[0] = complex(a+b, b-a)
	for k := splitPairs(work, 1, spectrum, rotations, 1); k < n; k++ {
		z, mirror := spectrum[k], cmplx.Conj(spectrum[n-k])
		odd := (z - mirror) * rotations[k]
		work[k] = z + mirror + complex(imag(odd), -real(odd))
	}
}

func run(enabled bool, count, length int, body func(lo, hi int)) {
	if enabled && count*length >= 4096 {
		parallel.Rows(count, body)
		return
	}
	body(0, count)
}
