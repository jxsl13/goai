// Package audio prepares speech input for audio encoders.
//
// In plain terms, decode a recording into mono samples and turn short
// overlapping windows of sound into a grid of frequency-band energies.
//
// Further reading: [Whisper audio preprocessing] and [Slaney mel filters].
//
// [Whisper audio preprocessing]: https://github.com/openai/whisper/blob/main/whisper/audio.py
// [Slaney mel filters]: https://librosa.org/doc/latest/generated/librosa.filters.mel.html
package audio

import (
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/realfft"
	"github.com/jxsl13/goai/tensor"
)

// SampleRate is the mono sample rate in Hz used by Whisper encoders.
const SampleRate = 16000

const (
	windowSize  = 400
	hop         = 160
	frequencies = windowSize/2 + 1
)

var hann = func() [windowSize]float64 {
	var w [windowSize]float64
	for i := range w {
		w[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/windowSize)
	}
	return w
}()

// Each triangular filter touches only a short contiguous run of FFT bins.
type band struct {
	first   int
	weights []float64
}

func melBank(bins int) []band {
	const knee = 1000
	step := math.Log(6.4) / 27
	top := 15 + math.Log(float64(SampleRate)/2/knee)/step
	edges := make([]float64, bins+2)
	for i := range edges {
		mel := top * float64(i) / float64(bins+1)
		if mel < 15 {
			edges[i] = mel * knee / 15
		} else {
			edges[i] = knee * math.Exp((mel-15)*step)
		}
	}
	bank := make([]band, bins)
	for i := range bank {
		left, center, right := edges[i], edges[i+1], edges[i+2]
		for k := range frequencies {
			hz := float64(k) * SampleRate / windowSize
			if hz <= left || hz >= right {
				continue
			}
			weight := min((hz-left)/(center-left), (right-hz)/(right-center))
			if len(bank[i].weights) == 0 {
				bank[i].first = k
			}
			bank[i].weights = append(bank[i].weights, weight*2/(right-left))
		}
	}
	return bank
}

var mel80, mel128 = melBank(80), melBank(128)

// WhisperLogMel returns a contiguous float32 tensor [bins, len(samples)/160]
// for unpadded 16 kHz mono samples. It uses a centered periodic Hann window,
// reflection at both edges, Slaney filters and clip-wide Whisper normalization.
// Supply at least one hop (160 samples) and either 80 or 128 bins. For models
// requiring fixed-length zero padding, pad samples before calling.
func WhisperLogMel(samples []float32, bins int) (*tensor.Tensor, error) {
	var bank []band
	switch bins {
	case 80:
		bank = mel80
	case 128:
		bank = mel128
	default:
		return nil, fmt.Errorf("audio: expected 80 or 128 mel bins, got %d", bins)
	}
	frames := len(samples) / hop
	if frames == 0 {
		return nil, fmt.Errorf("audio: need at least %d samples", hop)
	}
	// Partition the useful frames across workers before filling the
	// constant suffix of a zero-padded recording. A final reflected
	// window never reaches left of its own start for a complete hop.
	end := melEnd(samples)
	// The discarded suffix contains only signed zeros.
	if err := checkSamples(samples[:end]); err != nil {
		return nil, err
	}
	active := min(frames, (end+windowSize/2+hop-1)/hop)
	if end == 0 {
		active = 0
	}
	out := make([]float32, bins*frames)
	var clip struct {
		mu   sync.Mutex
		peak float32
	}
	clip.peak = -10
	work := func(lo, hi int) {
		local := float32(-10)
		var window [windowSize]float64

		var power [frequencies]float64
		// Track how far a run of zeros extends across overlapping
		// windows. Ordinary speech normally stops this check immediately.
		quietEnd := 0
		for frame := lo; frame < hi; frame++ {
			start := frame*hop - windowSize/2
			stop := start + windowSize
			if start >= 0 && stop <= len(samples) {
				quietEnd = max(quietEnd, start)
				for quietEnd < stop && samples[quietEnd] == 0 {
					quietEnd++
				}
				if quietEnd == stop {
					for m := range bank {
						out[m*frames+frame] = -10
					}
					continue
				}
				melWindow(&window, (*[windowSize]float32)(samples[start:stop]), &hann)
			} else {
				for j, w := range &hann {
					k := start + j
					if k < 0 {
						k = -k
					}
					if k >= len(samples) {
						k = len(samples) - 2 - (k - len(samples))
					}
					window[j] = float64(samples[k]) * w
				}
			}
			realfft.Power400(&power, &window)
			for m, filter := range bank {
				sum := 0.0
				bandPower := power[filter.first : filter.first+len(filter.weights)]
				for j, w := range filter.weights {
					sum += bandPower[j] * w
				}
				v := melLog(sum)
				local = max(local, v)
				out[m*frames+frame] = v
			}
		}
		clip.mu.Lock()
		clip.peak = max(clip.peak, local)
		clip.mu.Unlock()
	}
	if active >= 16 {
		parallel.Rows(active, work)
	} else {
		work(0, active)
	}
	floor := clip.peak - 8
	silence := (max(-10, floor) + 4) * .25
	normalize := func(lo, hi int) {
		for m := lo; m < hi; m++ {
			row := out[m*frames : (m+1)*frames]
			melNormalize(row[:active], floor)
			for i := active; i < frames; i++ {
				row[i] = silence
			}
		}
	}
	if len(out) >= 65536 {
		parallel.Rows(bins, normalize)
	} else {
		normalize(0, bins)
	}
	return tensor.WrapFloat32(tensor.Shape{bins, frames}, out), nil
}
