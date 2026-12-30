package audio

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
)

func ExampleWhisperLogMel() {
	features, err := WhisperLogMel(make([]float32, SampleRate), 128)
	if err != nil {
		panic(err)
	}
	fmt.Println(features.Shape()[0], features.Shape()[1])
	// Output: 128 100
}

func waveform(n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		j := int64(i)
		x[i] = float32((j*733+j*j*19)%65536-32768) / 32768
	}
	return x
}

func TestWhisperLogMel(t *testing.T) {
	samples := waveform(1733)
	clear(samples[340:1040])
	for _, bins := range []int{80, 128} {
		raw, err := os.ReadFile(fmt.Sprintf("testdata/whisper%d.f32", bins))
		if err != nil {
			t.Fatal(err)
		}
		spec, err := WhisperLogMel(samples, bins)
		if err != nil {
			t.Fatal(err)
		}
		values := spec.Storage().F32()
		if !slices.Equal([]int(spec.Shape()), []int{bins, 10}) || len(raw) != 4*len(values) {
			t.Fatal(spec.Shape(), len(raw))
		}
		var worst float64
		for i, v := range values {
			want := math.Float32frombits(little.Uint32(raw[4*i:]))
			worst = max(worst, math.Abs(float64(v-want)))
		}
		t.Logf("%d bins: max error %g", bins, worst)
		if !(worst <= 1e-5) {
			t.Fatalf("max error %g", worst)
		}
	}
}

func TestWhisperSilence(t *testing.T) {
	for _, n := range []int{160, 199, 200, 201, 320, 16000} {
		x, err := WhisperLogMel(make([]float32, n), 80)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range x.Storage().F32() {
			if v != -1.5 {
				t.Fatal(v)
			}
		}
	}
	for _, tc := range []struct{ n, bins int }{{0, 80}, {159, 128}, {400, 81}} {
		if _, err := WhisperLogMel(make([]float32, tc.n), tc.bins); err == nil {
			t.Fatal(tc)
		}
	}
}

func BenchmarkWhisperLogMel(b *testing.B) {
	for _, sec := range []int{1, 30} {
		samples := waveform(sec * SampleRate)
		for _, bins := range []int{80, 128} {
			b.Run(fmt.Sprintf("%ds/%d", sec, bins), func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := WhisperLogMel(samples, bins); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// A zero-padded suffix must get the same clip-wide normalization as
// silent internal frames. A tiny nonzero tail forces the ordinary path
// without changing any frame's float32 energy above the log floor.
func TestWhisperPaddedSuffix(t *testing.T) {
	for _, n := range []int{160, 1733, 16000, 16051} {
		for _, last := range []int{0, 1, 159, 160, 199, 200, 201, n / 2, n - 1} {
			if last >= n {
				continue
			}
			x := waveform(n)
			clear(x[last:])
			for _, bins := range []int{80, 128} {
				a, err := WhisperLogMel(x, bins)
				if err != nil {
					t.Fatal(err)
				}
				x[n-1] = 1e-30
				b, err := WhisperLogMel(x, bins)
				x[n-1] = 0
				if err != nil || !slices.Equal(a.Storage().F32(), b.Storage().F32()) {
					t.Fatalf("n=%d last=%d bins=%d: %v", n, last, bins, err)
				}
			}
		}
	}
}
