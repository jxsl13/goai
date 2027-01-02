package audio

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func melWorkload(name string) []float32 {
	n := SampleRate * 30
	switch name {
	case "bursts":
		// Alternating broadband bursts, silence, and low-level background
		// exercise the transition from the log floor to clip-wide clipping.
		x := waveform(SampleRate*12 + 113)
		for i := range x {
			switch (i / 3011) % 4 {
			case 1:
				x[i] *= 1e-4
			case 2:
				x[i] = 0
			case 3:
				x[i] *= .02
			}
		}
		return x
	case "short":
		n = SampleRate
	case "gaps":
		n = SampleRate*8 + 91
	}
	x := make([]float32, n)
	if name == "silent" {
		return x
	}
	for i := range x {
		if name == "padded" && i >= 3*SampleRate {
			break
		}
		if name == "gaps" && i%6400 > 3200 {
			continue
		}
		t := float64(i) / SampleRate
		x[i] = float32(.28*math.Sin(2*math.Pi*t*(220+14*t)) + .17*math.Sin(2*math.Pi*1890*t) + .06*math.Sin(2*math.Pi*5111*t))
	}
	return x
}

var melCases = []string{"bursts", "short", "full", "padded", "gaps", "silent"}

func BenchmarkMelWorkload(b *testing.B) {
	for _, name := range melCases {
		x := melWorkload(name)
		for _, bins := range []int{80, 128} {
			b.Run(fmt.Sprintf("%s%d", name, bins), func(b *testing.B) {
				for b.Loop() {
					if _, err := WhisperLogMel(x, bins); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportMelWorkload(t *testing.T) {
	dir := os.Getenv("GOAI_MEL_DIR")
	if dir == "" {
		t.Skip("set GOAI_MEL_DIR to export audio fixtures")
	}
	write := func(name string, x []float32) {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		err = binary.Write(f, binary.LittleEndian, x)
		if closeErr := f.Close(); closeErr != nil {
			t.Fatal(closeErr)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, name := range melCases {
		x := melWorkload(name)
		write(name+".in", x)
		for _, bins := range []int{80, 128} {
			y, err := WhisperLogMel(x, bins)
			if err != nil {
				t.Fatal(err)
			}
			values := y.Storage().F32()
			dst := make([]float32, len(values))
			for i := range dst {
				dst[i] = float32(math.NaN())
			}
			if _, err := WhisperLogMelInto(dst, x, bins); err != nil {
				t.Fatal(err)
			}
			for i, v := range values {
				if math.Float32bits(v) != math.Float32bits(dst[i]) {
					t.Fatalf("%s%d element %d differs with output reuse", name, bins, i)
				}
			}
			write(fmt.Sprintf("%s%d.out", name, bins), values)
		}
	}
}

func BenchmarkMelInto(b *testing.B) {
	for _, name := range melCases {
		x := melWorkload(name)
		for _, bins := range []int{80, 128} {
			b.Run(fmt.Sprintf("%s%d", name, bins), func(b *testing.B) {
				dst := make([]float32, bins*(len(x)/hop))
				for b.Loop() {
					if _, err := WhisperLogMelInto(dst, x, bins); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
