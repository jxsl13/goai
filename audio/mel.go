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
	if err := checkSamples(samples); err != nil {
		return nil, err
	}
	out := make([]float32, bins*frames)
	work := func(lo, hi int) {
		var window [windowSize]float64
		var spectrum [frequencies]complex128
		var power [frequencies]float64
		for frame := lo; frame < hi; frame++ {
			start := frame*hop - windowSize/2
			for j, w := range hann {
				k := start + j
				if k < 0 {
					k = -k
				}
				if k >= len(samples) {
					k = len(samples) - 2 - (k - len(samples))
				}
				window[j] = float64(samples[k]) * w
			}
			realfft.Forward400(&spectrum, &window)
			for k := range power {
				z := spectrum[k]
				power[k] = real(z)*real(z) + imag(z)*imag(z)
			}
			for m, filter := range bank {
				sum := 0.0
				for j, w := range filter.weights {
					sum += power[filter.first+j] * w
				}
				out[m*frames+frame] = float32(math.Log10(max(1e-10, sum)))
			}
		}
	}
	if frames >= 16 {
		parallel.Rows(frames, work)
	} else {
		work(0, frames)
	}
	peak := float32(-10)
	for _, x := range out {
		peak = max(peak, x)
	}
	for i, x := range out {
		out[i] = (max(x, peak-8) + 4) * 0.25
	}
	return tensor.WrapFloat32(tensor.Shape{bins, frames}, out), nil
}
