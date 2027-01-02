package realfft

import (
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

func TestForward400(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 17))
	plan := AxisPlan(400)
	work := make([]complex128, plan.WorkSize())
	var x [400]float64
	var got [201]complex128
	for trial := range 20 {
		for i := range x {
			x[i] = rng.NormFloat64()
			work[i] = complex(x[i], 0)
		}
		plan.Apply(work, false)
		Forward400(&got, &x)
		for i, v := range got {
			if !(cmplx.Abs(v-work[i]) < 1e-10) {
				t.Fatalf("trial %d bin %d: got %v, want %v", trial, i, v, work[i])
			}
		}
	}
}

func TestSpeechEightMatchesPlan(t *testing.T) {
	rng := rand.New(rand.NewPCG(92, 47))
	var samples [400]float64
	for i := range samples {
		samples[i] = rng.NormFloat64()
	}
	for i := range 25 {
		var got, want [8]complex128
		for j := range want {
			k := 2 * (i + 25*j)
			want[j] = complex(samples[k], samples[k+1])
		}
		AxisPlan(8).Apply(want[:], false)
		speechEight(&got, &samples, 2*i)
		if got != want {
			t.Fatalf("row %d got %v want %v", i, got, want)
		}
	}
}

func TestPower400(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 81))
	var x [400]float64
	var got [201]float64
	var spectrum [201]complex128
	for trial := range 128 {
		for i := range x {
			x[i] = rng.NormFloat64()
		}
		Forward400(&spectrum, &x)
		Power400(&got, &x)
		for k, z := range spectrum {
			want := real(z)*real(z) + imag(z)*imag(z)
			if got[k] != want {
				t.Fatalf("trial %d bin %d got %.17g want %.17g", trial, k, got[k], want)
			}
		}
	}
}

// Compare each optimized stage directly with the scalar path, including
// the offset inputs in the short pass and the crossing at bin 100.
func TestSpeechStages(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 11))
	for trial := range 64 {
		var samples [400]float64
		for i := range samples {
			samples[i] = rng.NormFloat64()
		}
		var got, want [200]complex128
		speechRows(&got, &samples)
		for i := range 25 {
			speechEight((*[8]complex128)(want[i*8:]), &samples, i*2)
		}
		if unpackSpeech(got) != want {
			t.Fatalf("eight-point rows trial %d", trial)
		}
		var tmp [200]complex128
		speechFives(&got, &tmp)
		var ref [200]complex128
		for i := range 5 {
			scalarFive(ref[i*40:], want[i*8:], 8)
		}
		if unpackSpeech(tmp) != ref {
			t.Fatalf("short stage trial %d", trial)
		}
		scalarFive(want[:], ref[:], 40)
		if got != want {
			t.Fatalf("long stage trial %d", trial)
		}
		var power, expected [201]float64
		power[0], power[200] = 1, 2
		expected = power
		powerBins(&power, &got)
		scalarPowerBins(&expected, &want)
		if power != expected {
			t.Fatalf("power stage trial %d", trial)
		}
	}
}

func unpackSpeech(v [200]complex128) [200]complex128 {
	if speechPacked {
		for i := 0; i < len(v); i += 2 {
			a, b := v[i], v[i+1]
			v[i], v[i+1] = complex(real(a), real(b)), complex(imag(a), imag(b))
		}
	}
	return v
}

func TestWorkspace400Reuse(t *testing.T) {
	var w Workspace400
	var x [400]float64
	var got, want [201]float64
	rng := rand.New(rand.NewPCG(442, 91))
	for i := range 64 {
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		if i%3 == 0 {
			clear(x[:])
		}
		Power400(&want, &x)
		w.Power(&got, &x)
		if got != want {
			t.Fatalf("workspace retained previous frame at trial %d", i)
		}
	}
}
