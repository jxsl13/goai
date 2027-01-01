package audio

import (
	"errors"
	"fmt"
	"math"
	"runtime"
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
	return resample(nil, samples, rate, false)
}

// ResampleInto converts finite mono samples to 16 kHz. It reuses dst
// from the beginning when its capacity is sufficient and allocates
// otherwise. Use the returned slice for the output length. Unlike
// [Resample], it copies input already at 16 kHz. Input and destination
// must not overlap. On error the destination may be partially written.
func ResampleInto(dst, samples []float32, rate int) ([]float32, error) {
	return resample(dst, samples, rate, true)
}

func resample(dst, samples []float32, rate int, into bool) ([]float32, error) {
	if !validRate(rate) || len(samples) == 0 {
		return nil, errors.New("audio: invalid sample rate or empty input")
	}
	end := len(samples)
	if rate != SampleRate {
		end = melEnd(samples)
	}
	// Only signed zeros were removed. All nonfinite values remain in the prefix.
	if err := checkSamples(samples[:end]); err != nil {
		return nil, err
	}
	if rate == SampleRate {
		if !into {
			return samples, nil
		}
		out := sampleBuffer(dst, len(samples))
		copy(out, samples)
		return out, nil
	}
	return resampleActive(dst, samples, rate, end)
}

// The caller has validated the sample rate and nonempty finite input.
// Integer PCM conversion guarantees finiteness by construction.
func resampleFinite(dst, samples []float32, rate int) ([]float32, error) {
	if rate == SampleRate {
		return samples, nil
	}
	return resampleActive(dst, samples, rate, melEnd(samples))
}

func resampleActive(dst, samples []float32, rate, end int) ([]float32, error) {
	n := (int64(len(samples))*SampleRate + int64(rate/2)) / int64(rate)
	if n < 1 || n > int64(math.MaxInt/4) {
		return nil, errors.New("audio: invalid resampled length")
	}
	out := sampleBuffer(dst, int(n))
	reuse := cap(dst) >= len(out)
	if end == 0 {
		if reuse {
			clear(out)
		}
		return out, nil
	}
	bank := resampleBank(rate, len(out))
	active := len(out)
	if end < len(samples) {
		// The nominal start of output i is floor(i*rate/SampleRate)
		// + 1 - radius. Rounding a phase can only advance this start.
		limit := ((int64(end)+int64(bank.radius)-1)*SampleRate + int64(rate) - 1) / int64(rate)
		active = int(min(int64(active), (limit+7)&^7))
		if reuse {
			clear(out[active:])
		}
	}
	bank.apply(out[:active], samples, reuse)
	if err := checkSamples(out[:active]); err != nil {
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
	pad                  int // shared zero gap between unpacked coefficient rows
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
	pad := 0
	if groups == 0 && wideFilter && rows >= 16 {
		// Four outputs share a source stream. Reserve three input
		// strides plus a phase carry, rounded up to a pair of taps.
		// Neighboring filters share the same zero gap.
		pad = ((3*rate+SampleRate-1)/SampleRate + 2) &^ 1
	}
	size += groups*span*64 + (rows+1)*pad*8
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
		f := newFilterBank(rate, phases, rows, radius, pad, cutoff, short)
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

func newFilterBank(rate, phases, rows, radius, pad int, cutoff float64, short bool) *filterBank {
	width := 2 * radius
	pitch := width + pad
	weights := make([]float64, rows*pitch+pad)
	// The windowed sinc is even. Build complementary phase rows
	// together, checking the rounded arguments before sharing a tap.
	// Normalize each row in its own ascending order.
	pairs := rows
	if !short {
		pairs = phases/2 + 1
	}
	build := func(lo, hi int) {
		for phase := lo; phase < hi; phase++ {
			frac := float64(phase) / float64(phases)
			if short {
				frac = float64(phase*rate%SampleRate) / SampleRate
			}
			row := weights[phase*pitch+pad:][:width]
			var sum float64
			// Phases zero and one half are their own reflections.
			// The final tap at phase zero has no partner.
			if frac == 0 || frac == .5 {
				center := width - 2 + int(2*frac)
				for j := range row {
					k := center - j
					if k >= 0 && k < j {
						row[j] = row[k]
					} else {
						row[j] = sincTap(float64(j+1-radius)-frac, radius, cutoff)
					}
					sum += row[j]
				}
			} else {
				for j := range row {
					row[j] = sincTap(float64(j+1-radius)-frac, radius, cutoff)
					sum += row[j]
				}
			}
			other := phases - phase
			if !short && other > phase && other < phases {
				mirror := weights[other*pitch+pad:][:width]
				offset := float64(other) / float64(phases)
				var total float64
				for j := range mirror {
					x := float64(j+1-radius) - offset
					k := width - 1 - j
					if x == -(float64(k+1-radius) - frac) {
						mirror[j] = row[k]
					} else {
						mirror[j] = sincTap(x, radius, cutoff)
					}
					total += mirror[j]
				}
				for j := range mirror {
					mirror[j] /= total
				}
			}
			for j := range row {
				row[j] /= sum
			}
		}
	}
	if len(weights) >= 8192 {
		parallel.Rows(pairs, build)
	} else {
		build(0, pairs)
	}
	return &filterBank{rate: rate, phases: phases, radius: radius, short: short, weights: weights, pad: pad}
}

func sincTap(x float64, radius int, cutoff float64) float64 {
	angle := math.Pi * x / float64(radius)
	window := 0.42 + 0.5*math.Cos(angle) + 0.08*math.Cos(2*angle)
	z := math.Pi * cutoff * x
	if z != 0 {
		window *= math.Sin(z) / z
	}
	return window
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

func (f *filterBank) apply(out, samples []float32, reuse bool) {
	blocks := len(out) / 8
	if len(out) >= 4096 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(blocks, func(lo, hi int) { f.band(out, samples, lo*8, hi*8, reuse) })
	} else {
		f.band(out, samples, 0, blocks*8, reuse)
	}
	f.scalar(out, samples, blocks*8, len(out))
}

// Check the union of all input windows for each output region.
// The right endpoint includes a possible one-sample phase wrap.
// Keep consecutive active regions together for the multi-period kernels.
func (f *filterBank) band(out, samples []float32, lo, hi int, reuse bool) {
	step := 128
	if len(f.packed) == 0 {
		step = 64
	}
	start := lo
	for i := lo; i+step <= hi; i += step {
		a := max(0, int(int64(i)*int64(f.rate)/SampleRate)+1-f.radius)
		b := min(len(samples), int(int64(i+step-1)*int64(f.rate)/SampleRate)+f.radius+2)
		if melEnd(samples[a:b]) != 0 {
			continue
		}
		if start < i {
			f.run(out, samples, start, i)
		}
		if reuse {
			clear(out[i : i+step])
		}
		start = i + step
	}
	if start < hi {
		f.run(out, samples, start, hi)
	}
}

func (f *filterBank) run(out, samples []float32, lo, hi int) {
	if len(f.packed) == 0 {
		f.unpacked(out, samples, lo, hi)
	} else {
		f.blocks(out, samples, lo/8, hi/8)
	}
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
func (f *filterBank) location(i int) (int, int) {
	pos := int64(i) * int64(f.rate)
	start := int(pos/SampleRate) + 1 - f.radius
	phase := (int(pos%SampleRate)*f.phases + SampleRate/2) / SampleRate
	if f.short {
		phase = i
	} else if phase == f.phases {
		start++
		phase = 0
	}
	return start, phase*(2*f.radius+f.pad) + f.pad
}

func (f *filterBank) window(i int) (int, []float64) {
	start, offset := f.location(i)
	return start, f.weights[offset:][:2*f.radius]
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
	if f.pad > 0 {
		lo = f.variableBlocks(out, samples, lo, hi)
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
