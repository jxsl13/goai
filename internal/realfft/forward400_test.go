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
