package audio

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

func validRate(rate int) bool { return rate >= 8000 && rate <= 192000 }

func checkSamples(samples []float32) error {
	if simd.AllFiniteF32(samples) {
		return nil
	}
	for i, x := range samples {
		if !(x >= -math.MaxFloat32 && x <= math.MaxFloat32) {
			return fmt.Errorf("audio: non-finite sample at %d", i)
		}
	}
	return nil
}

// Resample converts finite mono samples at 8–192 kHz to 16 kHz, rounding
// the output length to the nearest sample. At 16 kHz it returns the input.
func Resample(samples []float32, rate int) ([]float32, error) {
	if !validRate(rate) || len(samples) == 0 {
		return nil, errors.New("audio: invalid sample rate or empty input")
	}
	if err := checkSamples(samples); err != nil {
		return nil, err
	}
	return resampleFinite(nil, samples, rate)
}

// The caller has validated the sample rate and nonempty finite input.
// Integer PCM conversion guarantees finiteness by construction.
func resampleFinite(dst, samples []float32, rate int) ([]float32, error) {
	if rate == SampleRate {
		return samples, nil
	}
	n := (int64(len(samples))*SampleRate + int64(rate/2)) / int64(rate)
	if n < 1 || n > int64(math.MaxInt/4) {
		return nil, errors.New("audio: invalid resampled length")
	}
	out := sampleBuffer(dst, int(n))
	bank := resampleBank(rate, len(out))
	bank.apply(out, samples)
	if err := checkSamples(out); err != nil {
		return nil, err
	}
	return out, nil
}

func sampleBuffer(dst []float32, n int) []float32 {
	if cap(dst) >= n {
		return dst[:n]
	}
	return make([]float32, n)
}

// Each rate has a fixed sinc bank, except for clips shorter than the
// phase count. Those use exact fractions in output order. Bound both
// the number of retained clips' filter shapes and their total size.
type filterBank struct {
	rate, phases, radius int
	short                bool
	weights              []float64
	packed               []float64
	span                 int
}

type bankEntry struct {
	rate, rows, size int
	get              func() *filterBank
}

var bankCache struct {
	sync.Mutex
	entries [8]bankEntry
}

func resampleBank(rate, n int) *filterBank {
	// Exact phases for common rates (160 at 44.1 kHz). Bound the
	// filter bank for rates relatively prime to 16 kHz.
	a, b := rate, SampleRate
	for b != 0 {
		a, b = b, a%b
	}
	phases := min(SampleRate/a, 1024)
	cutoff := 0.94 * min(1.0, float64(SampleRate)/float64(rate))
	radius := int(math.Ceil(32 / cutoff))
	width := 2 * radius
	// For tiny clips compute just the phases touched, in output order.
	short := n < phases
	rows := min(n, phases)

	// In the exact case the filter pattern repeats every phases outputs.
	// Store one period of eight-output groups. For a short clip, each
	// output has its own row, so only complete groups are worth packing.
	groups := 0
	if short {
		groups = rows / 8
	} else if SampleRate/a == phases {
		groups = phases
		for i := 0; i < 3 && groups%2 == 0; i++ {
			groups /= 2
		}
	}
	span := width + (7*rate+SampleRate-1)/SampleRate
	size := rows * width * 8
	if groups*span*64 > 2<<20 {
		groups = 0
	}
	size += groups * span * 64
	bankCache.Lock()
	entries := bankCache.entries[:]
	for i, e := range entries {
		if e.rate == rate && e.rows == rows {
			copy(entries[1:i+1], entries[:i])
			entries[0] = e
			bankCache.Unlock()
			return e.get()
		}
	}
	get := sync.OnceValue(func() *filterBank {
		f := newFilterBank(rate, phases, rows, radius, cutoff, short)
		if groups > 0 {
			f.pack(groups, span)
		}
		return f
	})
	copy(entries[1:], entries)
	entries[0] = bankEntry{rate, rows, size, get}
	remaining := 12 << 20
	for i, e := range entries {
		remaining -= e.size
		if remaining < 0 {
			clear(entries[i:])
			break
		}
	}
	bankCache.Unlock()
	return get()
}

func newFilterBank(rate, phases, rows, radius int, cutoff float64, short bool) *filterBank {
	width := 2 * radius
	weights := make([]float64, rows*width)
	build := func(lo, hi int) {
		for phase := lo; phase < hi; phase++ {
			frac := float64(phase) / float64(phases)
			if short {
				frac = float64(phase*rate%SampleRate) / SampleRate
			}
			row := weights[phase*width:][:width]
			var sum float64
			for j := range row {
				x := float64(j+1-radius) - frac
				angle := math.Pi * x / float64(radius)
				window := 0.42 + 0.5*math.Cos(angle) + 0.08*math.Cos(2*angle)
				z := math.Pi * cutoff * x
				if z != 0 {
					window *= math.Sin(z) / z
				}
				row[j] = window
				sum += window
			}
			for j := range row {
				row[j] /= sum
			}
		}
	}
	if len(weights) >= 8192 {
		parallel.Rows(rows, build)
	} else {
		build(0, rows)
	}
	return &filterBank{rate: rate, phases: phases, radius: radius, short: short, weights: weights}
}

// Consecutive outputs overlap heavily. Shift their filters so that a
// single source sample feeds eight independent accumulators. Each lane
// still sees its taps in ascending order, including at the padded edges.
func (f *filterBank) pack(groups, span int) {
	f.span = span
	f.packed = make([]float64, groups*span*8)
	width := 2 * f.radius
	for block := range groups {
		base := block * 8 * f.rate / SampleRate
		for lane := range 8 {
			i := block*8 + lane
			phase := (i*f.rate%SampleRate*f.phases + SampleRate/2) / SampleRate
			if f.short {
				phase = i
			}
			offset := i*f.rate/SampleRate - base
			dst := (block*span+offset)*8 + lane
			for j, v := range f.weights[phase*width : (phase+1)*width] {
				f.packed[dst+j*8] = v
			}
		}
	}
}

func (f *filterBank) apply(out, samples []float32) {
	if len(f.packed) == 0 {
		work := func(lo, hi int) { f.unpacked(out, samples, lo, hi) }
		if len(out) >= 4096 {
			parallel.Rows(len(out), work)
		} else {
			work(0, len(out))
		}
		return
	}
	blocks := len(out) / 8
	work := func(lo, hi int) { f.blocks(out, samples, lo, hi) }
	if len(out) >= 4096 {
		parallel.Rows(blocks, work)
	} else {
		work(0, blocks)
	}
	f.scalar(out, samples, blocks*8, len(out))
}

func (f *filterBank) blocks(out, samples []float32, lo, hi int) {
	stride := 8 * f.span
	groups := len(f.packed) / stride
	// Each period repeats the same filter coefficients at an integral
	// input offset. Short clips instead store one filter per output.
	period := 8 * groups
	shift := period * f.rate / SampleRate
	for lo < hi {
		count := 1
		if !f.short {
			if wideFilter && hi-lo >= 4*groups {
				count = 4
			} else if hi-lo >= 2*groups {
				count = 2
			}
		}
		end := min(hi, lo+groups)
		for block := lo; block < end; block++ {
			start := int(int64(block*8)*int64(f.rate)/SampleRate) + 1 - f.radius
			w := f.packed[block%groups*stride:][:stride]
			dst := out[block*8:]
			if count > 1 && start >= 0 && start+(count-1)*shift+f.span <= len(samples) {
				if count == 4 {
					filter32(&dst[0], &samples[start], &w[0], f.span, shift, period)
				} else {
					filter16(dst, samples[start:], w, f.span, shift, period)
				}
				continue
			}
			for lane := range count {
				pos := start + lane*shift
				if pos >= 0 && pos+f.span <= len(samples) {
					filter8(dst[lane*period:], samples[pos:pos+f.span], w)
				} else {
					filterEdge(dst[lane*period:], samples, w, pos, f.span)
				}
			}
		}
		lo += count * groups
	}
}

func filterEdge(out, samples []float32, w []float64, start, span int) {
	// Samples outside the clip are zero. Skip those taps in all eight
	// lanes without clearing or copying a padded input window.
	left, right := max(0, -start), min(span, len(samples)-start)
	if right <= left {
		clear(out[:8])
		return
	}
	filter8(out, samples[start+left:start+right], w[left*8:right*8])
}

// Locate the first tap and the coefficient row for one output.
// Rounding can advance the sample when a phase wraps back to zero.
func (f *filterBank) window(i int) (int, []float64) {
	pos := int64(i) * int64(f.rate)
	start := int(pos/SampleRate) + 1 - f.radius
	phase := (int(pos%SampleRate)*f.phases + SampleRate/2) / SampleRate
	if f.short {
		phase = i
	} else if phase == f.phases {
		start++
		phase = 0
	}
	width := 2 * f.radius
	return start, f.weights[phase*width:][:width]
}

func (f *filterBank) scalar(out, samples []float32, lo, hi int) {
	for i := lo; i < hi; i++ {
		start, row := f.window(i)
		left, right := max(0, -start), min(len(row), len(samples)-start)
		src := samples[start+left : start+right]
		w := row[left:right]
		var sum float64
		for j, v := range src {
			sum += float64(v) * w[j]
		}
		out[i] = float32(sum)
	}
}

// For rounded phases or filters too large to pack, interleave four
// independent sums. Only the interior windows have a common tap count.
func (f *filterBank) unpacked(out, samples []float32, lo, hi int) {
	width := 2 * f.radius
	// Peel the left edge. Window starts are nondecreasing even
	// when the rounded phase advances the sample.
	for lo < hi {
		start, _ := f.window(lo)
		if start >= 0 {
			break
		}
		f.scalar(out, samples, lo, lo+1)
		lo++
	}
	for lo+4 <= hi {
		var w [4][]float64
		var src [4][]float32
		for j := range 4 {
			start, weights := f.window(lo + j)
			if start+width > len(samples) {
				f.scalar(out, samples, lo, hi)
				return
			}
			src[j] = samples[start:][:width]
			w[j] = weights
		}
		a, b, c, d := src[0][:width], src[1][:width], src[2][:width], src[3][:width]
		u, v, r, t := w[0][:width], w[1][:width], w[2][:width], w[3][:width]
		var s0, s1, s2, s3 float64
		for j, y := range a {
			s0 += float64(y) * u[j]
			s1 += float64(b[j]) * v[j]
			s2 += float64(c[j]) * r[j]
			s3 += float64(d[j]) * t[j]
		}
		out[lo], out[lo+1], out[lo+2], out[lo+3] = float32(s0), float32(s1), float32(s2), float32(s3)
		lo += 4
	}
	f.scalar(out, samples, lo, hi)
}
