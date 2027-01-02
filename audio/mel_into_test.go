package audio

import (
	"math"
	"slices"
	"testing"
)

func TestWhisperLogMelInto(t *testing.T) {
	for _, bins := range []int{80, 128} {
		for _, n := range []int{160, 319, 320, 160*17 + 1, 160*521 + 57, 160 * 1025} {
			x := waveform(n)
			size := bins * (n / hop)
			buf := make([]float32, size+2)
			for i := range buf {
				buf[i] = float32(math.NaN())
			}
			// Reuse a dirty buffer across active, partially padded and silent clips.
			for _, end := range []int{n, n / 3, 0} {
				clear(x[end:])
				want, err := WhisperLogMel(x, bins)
				if err != nil {
					t.Fatal(err)
				}
				got, err := WhisperLogMelInto(buf[1:1], x, bins)
				if err != nil {
					t.Fatal(err)
				}
				values := got.Storage().F32()
				if &values[0] != &buf[1] || cap(values) != size || !slices.Equal(values, want.Storage().F32()) || !slices.Equal(got.Shape(), want.Shape()) {
					t.Fatalf("bins=%d n=%d end=%d output or storage mismatch", bins, n, end)
				}
				if !math.IsNaN(float64(buf[0])) || !math.IsNaN(float64(buf[size+1])) {
					t.Fatal("destination guard overwritten")
				}
			}
			small := buf[1:size:size]
			small[0] = 42
			got, err := WhisperLogMelInto(small, x, bins)
			if err != nil || len(got.Storage().F32()) != size || small[0] != 42 {
				t.Fatal("short capacity")
			}
		}
	}
}

func TestWhisperLogMelIntoValidation(t *testing.T) {
	buf := waveform(1024)
	orig := slices.Clone(buf)
	x := waveform(640)
	x[37] = float32(math.Inf(-1))
	for _, tc := range []struct {
		dst, x []float32
		bins   int
	}{
		{buf, buf, 80}, {buf[:0], buf[16:], 128}, {buf[32:], buf[:640], 80},
		{buf, x, 80}, {buf, x[:159], 128}, {buf, orig, 81},
	} {
		if _, err := WhisperLogMelInto(tc.dst, tc.x, tc.bins); err == nil || !slices.Equal(buf, orig) {
			t.Fatal("invalid input accepted or output changed")
		}
	}
	if _, err := WhisperLogMelInto(buf[:0], buf[512:], 80); err != nil {
		t.Fatal(err)
	}
}
