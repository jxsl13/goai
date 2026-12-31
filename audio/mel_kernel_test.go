package audio

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/realfft"
)

func TestMelLogRounding(t *testing.T) {
	check := func(x float64) {
		want := float32(math.Log10(max(1e-10, x)))
		if got := melLog(x); math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("energy %.17g got %.9g want %.9g", x, got, want)
		}
	}
	check(0)
	check(1)
	for e := -34; e <= 275; e++ {
		for i := range 257 {
			x := math.Ldexp(1+float64(i)/256, e)
			check(x)
			check(math.Nextafter(x, 0))
		}
	}
	rng := rand.New(rand.NewPCG(45, 99))
	for range 100000 {
		x := rng.Float64()*92 - 10
		check(math.Pow(10, x))
		// Approach a float32 midpoint in log space from either side.
		a := float32(x)
		mid := (float64(a) + float64(math.Nextafter32(a, math.MaxFloat32))) * .5
		v := math.Pow(10, mid)
		check(v)
		check(math.Nextafter(v, 0))
		check(math.Nextafter(v, math.Inf(1)))
	}
}

func TestMelKernelTails(t *testing.T) {
	for n := 0; n < 100; n++ {
		x := make([]float32, n)
		for i := range x {
			x[i] = math.Float32frombits(1 << 31)
		}
		if melEnd(x) != 0 {
			t.Fatal("negative zero treated as signal")
		}
		for i := range x {
			x[i] = math.SmallestNonzeroFloat32
			if end := melEnd(x); end != i+1 {
				t.Fatalf("n=%d last=%d end=%d", n, i, end)
			}
			x[i] = 0
		}
		row := waveform(n + 2)
		want := slices.Clone(row)
		for i := 1; i <= n; i++ {
			want[i] = (max(want[i], -.25) + 4) * .25
		}
		melNormalize(row[1:n+1], -.25)
		if !slices.Equal(row, want) {
			t.Fatalf("normalize n=%d", n)
		}
	}
	for _, v := range []float32{float32(math.NaN()), float32(math.Inf(-1)), float32(math.Inf(1))} {
		x := make([]float32, 5000)
		x[33] = v
		if _, err := WhisperLogMel(x, 80); err == nil {
			t.Fatal("accepted invalid sample before zero padding")
		}
	}
}

func TestMelWindow(t *testing.T) {
	x := (*[400]float32)(waveform(401)[1:])
	var got [400]float64
	melWindow(&got, x, &hann)
	for i, v := range got {
		if v != float64(x[i])*hann[i] {
			t.Fatalf("sample %d: %g", i, v)
		}
	}
}

// Compute each frame independently, with no silent-frame or log shortcuts.
func TestMelFrameGroups(t *testing.T) {
	for _, n := range []int{160 * 8, 160*17 + 7, 160*101 + 159, 160*521 + 3} {
		x := waveform(n)
		for i := range x {
			switch (i / 877) % 5 {
			case 1:
				x[i] *= 1e-4
			case 2:
				x[i] = 0
			case 3:
				x[i] *= 1e-12
			}
		}
		for _, bank := range [][]band{mel80, mel128} {
			frames := len(x) / hop
			want := make([]float32, len(bank)*frames)
			peak := float32(-10)
			for frame := range frames {
				var samples [windowSize]float64
				for j, w := range &hann {
					k := frame*hop - windowSize/2 + j
					if k < 0 {
						k = -k
					}
					if k >= len(x) {
						k = 2*len(x) - 2 - k
					}
					samples[j] = float64(x[k]) * w
				}
				var spectrum [frequencies]complex128
				realfft.Forward400(&spectrum, &samples)
				for m, f := range bank {
					var sum float64
					for j, w := range f.weights {
						z := spectrum[f.first+j]
						power := real(z)*real(z) + imag(z)*imag(z)
						sum += w * power
					}
					v := float32(math.Log10(max(1e-10, sum)))
					want[m*frames+frame] = v
					peak = max(peak, v)
				}
			}
			for i, v := range want {
				want[i] = (max(v, peak-8) + 4) * .25
			}
			result, err := WhisperLogMel(x, len(bank))
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range result.Storage().F32() {
				if v != want[i] {
					t.Fatalf("n=%d bins=%d index=%d got %g want %g", n, len(bank), i, v, want[i])
				}
			}
		}
	}
}
