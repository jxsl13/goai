package audio

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Export identical input samples for internal/benchcompare/signal_compare.py.
// Conversion to the external file format is outside the measurement.
func TestSignalCompare(t *testing.T) {
	dir := os.Getenv("SIGNAL_COMPARE_DIR")
	if dir == "" {
		t.Skip("run via signal_compare.py")
	}
	write := func(name string, v []float32) {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(f, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	measure := func(name string, x []float32, run func() ([]float32, error)) {
		write(name+".in", x)
		var times []int64
		var result []float32
		var err error
		for rep := range 16 {
			start := time.Now()
			result, err = run()
			ns := time.Since(start).Nanoseconds()
			if err != nil {
				t.Fatal(err)
			}
			if rep != 0 {
				times = append(times, ns)
			}
		}
		slices.Sort(times)
		write(name+".out", result)
		fmt.Printf("SIGNAL %s %d\n", name, times[len(times)/2])
	}
	rates := []int{8000, 22050, 44100, 48000, 96000, 192000}
	resampleOnly := os.Getenv("GOAI_RESAMPLE_ONLY") == "1"
	if resampleOnly {
		rates = append(rates, 11025, 12000, 24000, 32000, 64000, 88200)
	}
	for _, rate := range rates {
		for _, ms := range []int{20, 1000} {
			x := make([]float32, rate*ms/1000)
			for i := range x {
				phase := 2 * math.Pi * float64(i) / float64(rate)
				x[i] = float32(.5*math.Sin(440*phase) + .25*math.Sin(1900*phase))
			}
			measure(fmt.Sprintf("resample-%d-%d", rate, ms), x, func() ([]float32, error) { return Resample(x, rate) })
		}
	}
	if resampleOnly {
		return
	}
	for _, active := range []int{1, 3, 30} {
		sec := active
		if active == 3 {
			sec = 30
		}
		x := waveform(SampleRate * sec)
		clear(x[active*SampleRate:])
		for _, bins := range []int{80, 128} {
			measure(fmt.Sprintf("mel-%d-%d", bins, active), x, func() ([]float32, error) {
				out, err := WhisperLogMel(x, bins)
				if err != nil {
					return nil, err
				}
				return out.Storage().F32(), nil
			})
		}
	}
}
