package classic

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/simd"
)

func TestSVCSMOStatusMatchesIndexPredicates(t *testing.T) {
	const C = 2.0
	for _, y := range []float64{-1, 1} {
		for _, alpha := range []float64{0, 0.5, C} {
			status := svcSMOStatus(y, alpha, C)
			wantUp := (y > 0 && alpha < C) || (y < 0 && alpha > 0)
			wantLow := (y > 0 && alpha > 0) || (y < 0 && alpha < C)
			if got := status&svcSMOIUp != 0; got != wantUp {
				t.Fatalf("I_up mismatch for y=%g alpha=%g: got %t want %t", y, alpha, got, wantUp)
			}
			if got := status&svcSMOILow != 0; got != wantLow {
				t.Fatalf("I_low mismatch for y=%g alpha=%g: got %t want %t", y, alpha, got, wantLow)
			}
		}
	}
}

// A working pair can move either index onto or off a bound. Updating it must
// preserve all other memberships, including its neighbours across word edges.
func TestSVCSMOBlockUpdate(t *testing.T) {
	const n = 129
	var sets [3]svcSMOBlock
	var expected [n]uint8
	for pass := range 4 {
		for i := range n {
			status := uint8((i + pass) % 4)
			sets[i/64].set(i, status)
			expected[i] = status
			for j, want := range expected {
				block, bit := sets[j/64], uint64(1)<<uint(j%64)
				if (block.up&bit != 0) != (want&svcSMOIUp != 0) ||
					(block.low&bit != 0) != (want&svcSMOILow != 0) {
					t.Fatalf("updated %d with %d, incorrect membership for %d", i, status, j)
				}
			}
		}
	}
}

// Compare with a one-row-at-a-time distance calculation using the same
// exponential as the selected build. Odd sizes cover both tail loops.
func TestRBFColumnBandMatchesScalarDistances(t *testing.T) {
	for _, d := range []int{1, 7, 20, 33} {
		rows, _ := svmBenchData(17, d)
		x := rows[3]
		for n := 0; n <= len(rows); n++ {
			want := make([]float64, n)
			for i, row := range rows[:n] {
				for j, v := range x {
					diff := v - row[j]
					want[i] += diff * diff
				}
			}
			simd.ExpScaledF64(want, want, -0.75)
			got := make([]float64, n+1)
			got[n] = -1
			rbfColumnBand(got[:n], x, rows, 0.75)
			for i := range want {
				if math.Float64bits(got[i]) != math.Float64bits(want[i]) {
					t.Fatalf("n=%d d=%d row=%d: got %g, want %g", n, d, i, got[i], want[i])
				}
			}
			if got[n] != -1 {
				t.Fatalf("n=%d d=%d: wrote beyond destination", n, d)
			}
		}
	}
}
