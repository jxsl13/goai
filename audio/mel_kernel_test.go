package audio

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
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
