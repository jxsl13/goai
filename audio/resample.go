package audio

import (
	"errors"
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/parallel"
)

func validRate(rate int) bool { return rate >= 8000 && rate <= 192000 }

func checkSamples(samples []float32) error {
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
	short := len(out) < phases
	rows := min(len(out), phases)
	weights := make([]float64, rows*width)
	for phase := range rows {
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
	work := func(lo, hi int) {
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
			var sum float64
			for j := max(0, -start); j < min(width, len(samples)-start); j++ {
				sum += float64(samples[start+j]) * row[j]
			}
			out[i] = float32(sum)
		}
	}
	if len(out) >= 4096 {
		parallel.Rows(len(out), work)
	} else {
		work(0, len(out))
	}
	if err := checkSamples(out); err != nil {
		return nil, err
	}
	return out, nil
}
