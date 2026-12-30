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
	if rate == SampleRate {
		return samples, nil
	}
	n := (int64(len(samples))*SampleRate + int64(rate/2)) / int64(rate)
	if n < 1 || n > int64(math.MaxInt/4) {
		return nil, errors.New("audio: invalid resampled length")
	}
	out := make([]float32, n)
	bank := resampleBank(rate, len(out))
	bank.apply(out, samples)
	if err := checkSamples(out); err != nil {
		return nil, err
	}
	return out, nil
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
		work := func(lo, hi int) { f.scalar(out, samples, lo, hi) }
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
	step := 8 * f.rate / SampleRate
	for block := lo; block < hi; block++ {
		start := int(int64(block*8)*int64(f.rate)/SampleRate) + 1 - f.radius
		w := f.packed[block%groups*stride:][:stride]
		if groups == 1 && !f.short && block+1 < hi && start >= 0 && start+f.span+step <= len(samples) {
			filter16(out[block*8:], samples[start:], w, f.span, step)
			block++
		} else if start >= 0 && start+f.span <= len(samples) {
			filter8(out[block*8:], samples[start:start+f.span], w)
		} else {
			filterEdge(out[block*8:], samples, w, start, f.span)
		}
	}
}

func filterEdge(out, samples []float32, w []float64, start, span int) {
	// At 192 kHz the widest supported filter uses 818 taps and
	// the last lane starts 84 samples after the first.
	var padded [902]float32
	left, right := max(0, -start), min(span, len(samples)-start)
	copy(padded[left:right], samples[start+left:start+right])
	filter8(out, padded[:span], w)
}

func (f *filterBank) scalar(out, samples []float32, lo, hi int) {
	rate, phases, radius, short, weights := f.rate, f.phases, f.radius, f.short, f.weights
	width := 2 * radius
	for i := lo; i < hi; i++ {
		pos := int64(i) * int64(rate)
		start := int(pos/SampleRate) + 1 - radius
		phase := (int(pos%SampleRate)*phases + SampleRate/2) / SampleRate
		if short {
			phase = i
		} else if phase == phases {
			start++
			phase = 0
		}
		row := weights[phase*width:][:width]
		left, right := max(0, -start), min(width, len(samples)-start)
		src := samples[start+left : start+right]
		w := row[left:right]
		var sum float64
		for j, v := range src {
			sum += float64(v) * w[j]
		}
		out[i] = float32(sum)
	}
}
