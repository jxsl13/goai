package audio

import (
	"math"
	"math/rand/v2"
	"testing"
)

// Check all phase transitions across a second including rounded
// carries, exact periods too large to pack and short filter banks.
func TestVariableWindows(t *testing.T) {
	rng := rand.New(rand.NewPCG(337, 11))
	for _, rate := range []int{8001, 15999, 16001, 22051, 37373, 44101, 48001, 95999, 191980, 191999} {
		for _, n := range []int{rate / 20, rate + 29} {
			x := make([]float32, n+2)
			x[0], x[n+1] = float32(math.NaN()), float32(math.NaN())
			x = x[1 : n+1 : n+1]
			for i := range x {
				x[i] = float32(rng.NormFloat64())
				if i%7 == 0 {
					x[i] = math.SmallestNonzeroFloat32
				}
				if i%11 == 0 {
					x[i] = math.Float32frombits(1 << 31)
				}
			}
			want := scalarResample(x, rate)
			f := resampleBank(rate, len(want))
			if len(f.packed) != 0 {
				continue
			}
			if wideFilter && f.pad == 0 {
				t.Fatal("missing alignment padding")
			}
			for i := 0; i < len(want); i++ {
				start, offset := f.location(i)
				if offset < f.pad || offset+2*f.radius+f.pad > len(f.weights) {
					t.Fatalf("invalid weight range %d/%d/%d", rate, n, i)
				}
				if i >= 3 && wideFilter {
					prev, _ := f.location(i - 3)
					if start < prev || start-prev > f.pad {
						t.Fatalf("window gap exceeds padding %d/%d/%d", rate, n, i)
					}
				}
			}
			for _, chunk := range []int{16, 17, 31, 513, len(want)} {
				got := make([]float32, len(want)+2)
				for lo := 0; lo < len(want); lo += chunk {
					hi := min(len(want), lo+chunk)
					got[hi+1] = 19
					f.unpacked(got[1:len(got)-1], x, lo, hi)
					if got[hi+1] != 19 || got[0] != 0 {
						t.Fatal("crossed worker boundary")
					}
				}
				for j, v := range want {
					if math.Float32bits(got[j+1]) != math.Float32bits(v) {
						t.Fatalf("rate %d n %d chunk %d index %d: %g want %g", rate, n, chunk, j, got[j+1], v)
					}
				}
			}
		}
	}
}
