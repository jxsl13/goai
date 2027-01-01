package audio

import (
	"fmt"
	"math"
	"testing"
)

func ExampleResampleInto() {
	dst := make([]float32, 0, 320)
	samples, err := ResampleInto(dst, make([]float32, 960), 48000)
	fmt.Println(len(samples), err)
	// Output: 320 <nil>
}

func BenchmarkResampleInto(b *testing.B) {
	for _, c := range resampleSpanCases {
		x := c.data()
		dst := make([]float32, 0, (c.n*SampleRate+c.rate/2)/c.rate)
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := ResampleInto(dst, x, c.rate); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestResampleIntoSpans(t *testing.T) {
	for _, rate := range []int{8000, 11025, 16000, 22050, 44100, 44101, 48000, 96000, 191999, 192000} {
		for _, n := range []int{19, 129, 255, 513, 1313, rate/2 + 13} {
			x := make([]float32, n)
			for i := range x {
				x[i] = math.Float32frombits(1 << 31)
			}
			for _, pos := range []int{-1, 0, 63, 64, 127, 128, n / 2, n - 1} {
				if pos >= n {
					continue
				}
				if pos >= 0 {
					x[pos] = .75
				}
				want := scalarResample(x, rate)
				dst := make([]float32, len(want)+2)
				for i := range dst {
					dst[i] = 42
				}
				got, err := ResampleInto(dst[1:1:len(dst)-1], x, rate)
				if err != nil || len(got) != len(want) || &got[0] != &dst[1] || dst[0] != 42 || dst[len(dst)-1] != 42 {
					t.Fatalf("rate %d n %d pos %d err %v", rate, n, pos, err)
				}
				for i, v := range got {
					if math.Float32bits(v) != math.Float32bits(want[i]) {
						t.Fatalf("rate %d n %d pos %d index %d got %g want %g", rate, n, pos, i, v, want[i])
					}
				}
				if pos >= 0 {
					x[pos] = 0
				}
			}
		}
	}
}

func TestResampleIntoErrors(t *testing.T) {
	x := make([]float32, 48000)
	for _, pos := range []int{0, 31, len(x) - 1} {
		x[pos] = float32(math.NaN())
		if _, err := ResampleInto(nil, x, 48000); err == nil {
			t.Fatalf("accepted nonfinite at %d", pos)
		}
		x[pos] = 0
	}
	if _, err := ResampleInto(nil, x[:1], 192000); err == nil {
		t.Fatal("empty result accepted")
	}
}

func TestResampleIntoGaps(t *testing.T) {
	for _, rate := range []int{8000, 11025, 22050, 44100, 44101, 48000, 88200, 96000, 192000} {
		x := waveform(rate + 137)
		for start := 0; start < len(x); start += rate / 6 {
			stop := min(len(x), start+rate/9)
			clear(x[start:stop])
			if start > 0 {
				x[start-1] = math.SmallestNonzeroFloat32
			}
			if stop < len(x) {
				x[stop] = -.5
			}
		}
		want := scalarResample(x, rate)
		dst := make([]float32, len(want)+17)
		for i := range dst {
			dst[i] = float32(math.NaN())
		}
		got, err := ResampleInto(dst[:1], x, rate)
		if err != nil || len(got) != len(want) || &got[0] != &dst[0] || !math.IsNaN(float64(dst[len(got)])) {
			t.Fatalf("rate %d destination %v", rate, err)
		}
		for i, v := range got {
			if math.Float32bits(v) != math.Float32bits(want[i]) {
				t.Fatalf("rate %d sample %d got %g want %g", rate, i, v, want[i])
			}
		}
	}
}

func TestResampleIntoCapacity(t *testing.T) {
	x := waveform(133)
	for _, rate := range []int{8000, 16000, 22050, 48000} {
		want, err := Resample(x, rate)
		if err != nil {
			t.Fatal(err)
		}
		for _, size := range []int{0, 1, len(want) - 1, len(want), len(want) + 1} {
			dst := make([]float32, size)
			got, err := ResampleInto(dst[:0], x, rate)
			if err != nil || len(got) != len(want) || &got[0] == &x[0] {
				t.Fatalf("rate %d size %d: %v", rate, size, err)
			}
			if size >= len(got) && &got[0] != &dst[0] {
				t.Fatalf("destination not reused")
			}
			for i, v := range got {
				if v != want[i] {
					t.Fatalf("rate %d sample %d", rate, i)
				}
			}
		}
	}
}
