//go:build darwin && cgo

package gpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

func TestMetalResidentSamplerMatchesReference(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const n = 4096
	lastN := nlp.WithPenaltyWindow(3)
	for _, tc := range []struct {
		name string
		opts []nlp.SamplerOption
	}{
		{"top-p", []nlp.SamplerOption{nlp.WithTemperature(.8), nlp.WithTopK(0), nlp.WithTopP(.9)}},
		{"min-p", []nlp.SamplerOption{nlp.WithTemperature(.7), nlp.WithTopK(0), nlp.WithTopP(0), nlp.WithMinP(.05)}},
		{"presence", []nlp.SamplerOption{nlp.WithTemperature(.6), nlp.WithTopK(5), nlp.WithTopP(.95), nlp.WithPresencePenalty(1.5), lastN}},
		{"repeat", []nlp.SamplerOption{nlp.WithTemperature(.6), nlp.WithTopK(5), nlp.WithTopP(.95), nlp.WithRepeatPenalty(1.3), nlp.WithFrequencyPenalty(.3), lastN}},
		{"boost", []nlp.SamplerOption{nlp.WithTemperature(.6), nlp.WithTopK(5), nlp.WithTopP(.95), nlp.WithPresencePenalty(-2), lastN}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := make([]float32, n)
			logits := make([]float64, n)
			history := []int{2, 1, -1, 2, 2}
			b, err := metal.NewDeviceBufferF32(raw)
			if err != nil {
				t.Fatal(err)
			}
			defer b.Release()
			reference := nlp.NewSampler(37, tc.opts...)
			fast := newResidentSampler(nlp.NewSampler(37, tc.opts...), b, n, history)
			if fast == nil {
				t.Fatal("resident sampler was not selected")
			}
			for step := range 96 {
				for i := range raw {
					if i < 9 {
						raw[i] = float32(4 - float64(i)*.27 + 0.07*math.Sin(float64(i*9+step)))
					} else {
						raw[i] = -16 + float32(i%19)*.125
					}
					if step%5 == 0 {
						raw[i] -= 5 // exercise the negative-logit repetition rule
					}
					logits[i] = float64(raw[i])
				}
				if err := b.UploadF32(raw); err != nil {
					t.Fatal(err)
				}
				want := reference.SampleWithHistory(logits, history)
				got, used, err := fast.sample()
				if err != nil || !used || got != want {
					t.Fatalf("step %d: resident token=%d, used=%v, error=%v, host=%d", step, got, used, err, want)
				}
				history = append(history, got)
				fast.advance(history)
			}
		})
	}
}

func TestMetalResidentSamplingFallsBackWithoutDrawing(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const n = 2048
	logits := make([]float32, n)
	buf, err := metal.NewDeviceBufferF32(logits)
	if err != nil {
		t.Fatal(err)
	}
	defer buf.Release()
	for _, opts := range [][]nlp.SamplerOption{
		{nlp.WithTopK(0), nlp.WithTopP(.9)},
		{nlp.WithTopK(0), nlp.WithTopP(.4)}, // enough shortlist mass, but a tie reaches beyond it
		{nlp.WithTopK(0), nlp.WithTopP(0), nlp.WithMinP(.05)},
	} {
		s := nlp.NewSampler(22, opts...)
		reference := nlp.NewSampler(22, opts...)
		fast := newResidentSampler(s, buf, n, nil)
		if fast == nil {
			t.Fatal("expected resident capability")
		}
		if _, used, err := fast.sample(); used || err != nil {
			t.Fatalf("flat vocabulary should fall back: %t %v", used, err)
		}
		values := make([]float64, n)
		if a, b := s.Sample(values), reference.Sample(values); a != b {
			t.Fatal("fallback consumed the sampler's RNG")
		}
	}
}

// TestResidentSamplerRefusesTemperatureLastFilters checks that the resident
// top-p and min-p kernels, which filter the scaled distribution, are not
// chosen for temperature-last samplers whose filters the order changes,
// while the penalty path that applies the sampler to the device's top-k
// candidates still is.
func TestResidentSamplerRefusesTemperatureLastFilters(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	const n = 4096
	b, err := metal.NewDeviceBufferF32(make([]float32, n))
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	last := nlp.WithTemperatureLast()
	for _, tc := range []struct {
		name string
		opts []nlp.SamplerOption
		want bool
	}{
		{"top-p", []nlp.SamplerOption{nlp.WithTemperature(.8), nlp.WithTopK(0), nlp.WithTopP(.9), last}, false},
		{"min-p", []nlp.SamplerOption{nlp.WithTemperature(.7), nlp.WithTopK(0), nlp.WithTopP(0), nlp.WithMinP(.05), last}, false},
		{"dynatemp", []nlp.SamplerOption{nlp.WithTemperature(.7), nlp.WithTopK(0), nlp.WithTopP(.9), nlp.WithDynamicTemperature(.3, 1)}, false},
		{"temperature 1", []nlp.SamplerOption{nlp.WithTemperature(1), nlp.WithTopK(0), nlp.WithTopP(.9), last}, true},
		{"candidates", []nlp.SamplerOption{nlp.WithTemperature(.6), nlp.WithTopK(5), nlp.WithTopP(.95), nlp.WithPresencePenalty(1.5), last}, true},
	} {
		if got := newResidentSampler(nlp.NewSampler(1, tc.opts...), b, n, []int{1}) != nil; got != tc.want {
			t.Errorf("%s: resident sampler chosen %v, want %v", tc.name, got, tc.want)
		}
	}
}
