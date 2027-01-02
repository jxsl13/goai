package vision

import (
	"image"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// RGBResizer reuses the filter coefficients and temporary buffers for
// repeated [ResizeRGB] operations. Its zero value is ready to use.
// Do not copy a resizer after use or call it concurrently. Assign a
// new zero value to release retained buffers after a large image.
type RGBResizer struct {
	job           *resizeJob
	plan          resizePlan
	stage, packed []byte
	workers       []resizeScratch
}

type resizePlan struct {
	src, size            image.Point
	gray                 bool
	horizontal, vertical []bicubicTap
	filterRow            horizontalFilter
	vector               bool
}

type resizeScratch struct {
	pixels []byte
	sums   []int32
}

// ResizeInto returns the same packed RGB bytes as [ResizeRGB]. It
// overwrites dst from the beginning if its capacity is sufficient,
// and otherwise allocates a new output. Keep dst disjoint from the
// source pixels. The resizer retains neither the source nor dst.
// Different sizes or pixel formats may be passed on successive calls.
func (r *RGBResizer) ResizeInto(dst []byte, img image.Image, size image.Point) ([]byte, error) {
	return r.resize(dst, img, size, bicubicFilter, nativeResample)
}

func resizeBuffer[T byte | int32](dst []T, n int) []T {
	if cap(dst) < n {
		return make([]T, n)
	}
	return dst[:n]
}

// Only the public reusable bicubic path passes a non-nil receiver.
// Grayscale and color taps differ when a packed RGB kernel is active.
func (r *RGBResizer) filters(src, size image.Point, gray bool, filter resampleFilter, kernels resampleKernels) resizePlan {
	if r != nil && r.plan.src == src && r.plan.size == size && r.plan.gray == gray {
		return r.plan
	}
	plan := resizePlan{src: src, size: size, gray: gray}
	align := 1
	if kernels.horizontal != nil && src.X/size.X >= 2 && size.X >= 8 && filter.radius <= 2 {
		align = 8
		plan.vector = true
		plan.filterRow = kernels.horizontal
	}
	plan.horizontal = resampleTaps(src.X, size.X, filter, align)
	if plan.vector && !gray && kernels.prepare != nil {
		plan.filterRow = kernels.prepare(plan.horizontal, src.Y)
	}
	plan.vertical = resampleTaps(src.Y, size.Y, filter, 1)
	if r != nil {
		r.plan = plan
	}
	return plan
}

// A job exists for the duration of a call. Clear the reusable job
// before returning so it never keeps caller-owned buffers alive.
type resizeJob struct {
	plan                       resizePlan
	kernels                    resampleKernels
	pix, stage, out            []byte
	stride, channels, rowBytes int
	jpeg                       *image.YCbCr
	rgba                       *image.RGBA
	workers                    []resizeScratch
	chunk, extra               int
	verticalPass               bool
	dispatch                   func(int, int)
}

func (j *resizeJob) run(r *RGBResizer, h int, vertical bool) {
	parts := 1
	if h*j.plan.size.X >= 32*1024 {
		parts = min(h, parallel.Workers(), runtime.GOMAXPROCS(0))
	}
	if r != nil {
		if len(r.workers) < parts {
			r.workers = append(r.workers, make([]resizeScratch, parts-len(r.workers))...)
		}
		j.workers = r.workers
	}
	j.chunk, j.extra = h/parts, h%parts
	j.verticalPass = vertical
	if parts == 1 {
		j.bands(0, 1)
		return
	}
	if j.dispatch == nil {
		j.dispatch = j.bands
	}
	parallel.Rows(parts, j.dispatch)
}

// Logical bands own separate scratch even when several execute inline.
// A pass finishes before the job is reconfigured for the other axis.
func (j *resizeJob) bands(lo, hi int) {
	for i := lo; i < hi; i++ {
		var tmp *resizeScratch
		if j.workers != nil {
			tmp = &j.workers[i]
		}
		start, end := i*j.chunk+min(i, j.extra), (i+1)*j.chunk+min(i+1, j.extra)
		if j.verticalPass {
			j.vertical(start, end, tmp)
		} else {
			j.horizontal(start, end, tmp)
		}
	}
}

func (s *resizeScratch) bytes(n int) []byte {
	if s == nil {
		return make([]byte, n)
	}
	s.pixels = resizeBuffer(s.pixels, n)
	return s.pixels
}

func (s *resizeScratch) accum(n int) []int32 {
	if s == nil {
		return make([]int32, n)
	}
	s.sums = resizeBuffer(s.sums, n)
	return s.sums
}
