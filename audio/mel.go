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
	"github.com/jxsl13/goai/internal/strided"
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
	return WhisperLogMelInto(nil, samples, bins)
}

// WhisperLogMelInto computes [WhisperLogMel] using the beginning of dst
// when its capacity holds bins*(len(samples)/160) values. Otherwise it
// allocates new storage. The returned tensor aliases the chosen storage.
// Consume or copy its contents before reusing that storage. Overlapping
// input and output are rejected. Errors leave the destination untouched.
func WhisperLogMelInto(dst, samples []float32, bins int) (*tensor.Tensor, error) {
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
	n := bins * frames
	out := sampleBuffer(dst, n)[:n:n]
	if strided.OverlapF32(out, samples) {
		return nil, fmt.Errorf("audio: mel output overlaps samples")
	}
	if end == 0 {
		// Every band has log energy -10. The clip-wide floor is -18,
		// so normalization produces (-10+4)/4 for the entire tensor.
		melFill(out, -1.5)
		return tensor.WrapFloat32(tensor.Shape{bins, frames}, out), nil
	}
	active := min(frames, (end+windowSize/2+hop-1)/hop)
	var clip struct {
		mu   sync.Mutex
		peak float32
	}
	clip.peak = -10
	work := func(lo, hi int) {
		local := float32(-10)
		cutoff := 1e-10
		var fft realfft.Workspace400
		var window [windowSize]float64

		var block [4][frequencies]float64
		power := &block[0]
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
				// Reuse each filter across adjacent frames and store its results
				// contiguously. Keep the silence shortcut for quiet stretches.
				if frame+4 <= hi && stop+3*hop <= len(samples) && samples[start+3*hop] != 0 {
					fft.Power(power, &window)
					for lane := 1; lane < 4; lane++ {
						off := start + lane*hop
						melWindow(&window, (*[windowSize]float32)(samples[off:]), &hann)
						fft.Power(&block[lane], &window)
					}
					local = max(local, melBands4(out[frame:], frames, bank, &block, cutoff))
					// The clip peak can only grow. Once we have a local peak,
					// use a conservative lower bound on the final clipping floor.
					// Leave 0.001 log units for rounding at both thresholds.
					if cutoff == 1e-10 && local > -1.99 {
						cutoff = math.Pow(10, float64(local)-8.001)
					}
					frame += 3
					continue
				}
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
			fft.Power(power, &window)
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
		// All rows in a worker's range have the same padded tail.
		// Fill it once, then use a bulk copy within that range.
		tail := out[lo*frames+active : (lo+1)*frames]
		for i := range tail {
			tail[i] = silence
		}
		for m := lo; m < hi; m++ {
			row := out[m*frames : (m+1)*frames]
			melNormalize(row[:active], floor)
			if m != lo && active < frames {
				copy(row[active:], tail)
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

func melBands4(out []float32, stride int, bank []band, power *[4][frequencies]float64, cutoff float64) float32 {
	peak := float32(-10)
	for m, f := range bank {
		lo, hi := f.first, f.first+len(f.weights)
		a, b := power[0][lo:hi], power[1][lo:hi]
		c, d := power[2][lo:hi], power[3][lo:hi]
		var s0, s1, s2, s3 float64
		for j, w := range f.weights {
			s0 += a[j] * w
			s1 += b[j] * w
			s2 += c[j] * w
			s3 += d[j] * w
		}
		if max(s0, s1, s2, s3) <= cutoff {
			*(*[4]float32)(out[m*stride:]) = [4]float32{-10, -10, -10, -10}
			continue
		}
		v0, v1, v2, v3 := melLog(s0), melLog(s1), melLog(s2), melLog(s3)
		peak = max(peak, v0, v1, v2, v3)
		*(*[4]float32)(out[m*stride:]) = [4]float32{v0, v1, v2, v3}
	}
	return peak
}
