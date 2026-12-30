package audio

import (
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
)

// The original scalar equation, independent of the cache, layout and
// block selection. Recompute just the rows needed by each clip.
func scalarResample(x []float32, rate int) []float32 {
	if rate == SampleRate {
		return x
	}
	y := make([]float32, (len(x)*SampleRate+rate/2)/rate)
	a, b := rate, SampleRate
	for b != 0 {
		a, b = b, a%b
	}
	phases := min(SampleRate/a, 1024)
	cutoff := 0.94 * min(1.0, float64(SampleRate)/float64(rate))
	radius := int(math.Ceil(32 / cutoff))
	rows := make([][]float64, phases)
	for i := range y {
		pos := int64(i) * int64(rate)
		start := int(pos/SampleRate) + 1 - radius
		phase := (int(pos%SampleRate)*phases + SampleRate/2) / SampleRate
		if phase == phases {
			phase = 0
			start++
		}
		frac := float64(phase) / float64(phases)
		if len(y) < phases {
			phase = i
			start = int(pos/SampleRate) + 1 - radius
			frac = float64(pos%SampleRate) / SampleRate
		}
		if rows[phase] == nil {
			row := make([]float64, 2*radius)
			var total float64
			for j := range row {
				v := float64(j+1-radius) - frac
				angle := math.Pi * v / float64(radius)
				w := .42 + .5*math.Cos(angle) + .08*math.Cos(2*angle)
				z := math.Pi * cutoff * v
				if z != 0 {
					w *= math.Sin(z) / z
				}
				row[j] = w
				total += w
			}
			for j := range row {
				row[j] /= total
			}
			rows[phase] = row
		}
		var sum float64
		for j, w := range rows[phase] {
			if k := start + j; k >= 0 && k < len(x) {
				sum += float64(x[k]) * w
			}
		}
		y[i] = float32(sum)
	}
	return y
}

func TestResampleExact(t *testing.T) {
	for _, rate := range []int{8000, 11025, 16000, 22050, 24000, 32000, 44100, 44101, 48000, 88200, 96000, 192000, 191999} {
		for _, n := range []int{1, 8, 19, 100, 157, 320, 880, 881, 882, 883, 3001, rate/3 + 5} {
			x := waveform(n)
			want := scalarResample(x, rate)
			got, err := Resample(x, rate)
			if len(want) == 0 {
				if err == nil {
					t.Fatal("zero length accepted")
				}
				continue
			}
			if err != nil || len(got) != len(want) {
				t.Fatalf("rate %d n %d length %d want %d err %v", rate, n, len(got), len(want), err)
			}
			for i, v := range got {
				if math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("rate %d n %d index %d got %g want %g", rate, n, i, v, want[i])
				}
			}
		}
	}
}

func TestResampleConcurrent(t *testing.T) {
	rates := []int{8000, 11025, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 192000}
	x := waveform(1601)
	var wg sync.WaitGroup
	for _, rate := range rates {
		want := scalarResample(x, rate)
		for range 4 {
			wg.Go(func() {
				got, err := Resample(x, rate)
				if err != nil || !slices.Equal(got, want) {
					t.Errorf("rate %d: %v", rate, err)
				}
			})
		}
	}
	wg.Wait()
}

func TestResampleNonfinite(t *testing.T) {
	for _, bad := range []float32{float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))} {
		for _, i := range []int{0, 15, 16, 32} {
			x := make([]float32, 33)
			x[i] = bad
			if _, err := Resample(x, 44100); err == nil || err.Error() != fmt.Sprintf("audio: non-finite sample at %d", i) {
				t.Fatalf("sample %d: %v", i, err)
			}
		}
	}
}
