package audio

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Start and end inside periods, as happens at parallel worker boundaries.
// Input and output have offset backing arrays. Sentinels catch writes to
// adjacent workers and reading a source value past the clip.
func TestResamplePeriods(t *testing.T) {
	rng := rand.New(rand.NewPCG(81, 961))
	for _, rate := range []int{8000, 11025, 12000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000} {
		x := make([]float32, rate+2)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		x[0], x[len(x)-1] = float32(math.NaN()), float32(math.NaN())
		x = x[1 : len(x)-1 : len(x)-1]
		want := scalarResample(x, rate)
		bank := resampleBank(rate, len(want))
		groups := len(bank.packed) / (8 * bank.span)
		if groups == 0 {
			t.Fatalf("missing packed bank rate %d", rate)
		}
		for _, start := range []int{0, 1, 7, groups + 3, 2*groups + 1} {
			for _, width := range []int{1, 2*groups - 1, 2 * groups, 4*groups - 1, 4 * groups, 4*groups + 1, 7*groups + 3} {
				for _, lo := range []int{start, len(want)/8 - start - width} {
					if lo < 0 || lo+width > len(want)/8 {
						continue
					}
					got := make([]float32, len(want)+2)
					got[lo*8], got[(lo+width)*8+1] = 71, 89
					bank.blocks(got[1:len(got)-1], x, lo, lo+width)
					if got[lo*8] != 71 || got[(lo+width)*8+1] != 89 {
						t.Fatalf("rate=%d lo=%d width=%d overrun", rate, lo, width)
					}
					for j := lo * 8; j < (lo+width)*8; j++ {
						if math.Float32bits(got[j+1]) != math.Float32bits(want[j]) {
							t.Fatalf("rate=%d lo=%d width=%d index=%d", rate, lo, width, j)
						}
					}
				}
			}
		}
	}
}

func TestResampleUnpackedTails(t *testing.T) {
	for _, rate := range []int{8001, 15999, 16001, 44101, 191999} {
		x := waveform(rate/3 + 9)
		for i := range x {
			if i%7 == 0 {
				x[i] = math.SmallestNonzeroFloat32
			}
			if i%11 == 0 {
				x[i] = float32(math.Copysign(0, -1))
			}
		}
		want := scalarResample(x, rate)
		bank := resampleBank(rate, len(want))
		if len(bank.packed) != 0 {
			t.Fatalf("unexpected packed rate %d", rate)
		}
		for _, width := range []int{1, 3, 4, 5, 17, 257, 1027} {
			got := make([]float32, len(want))
			for start := 0; start < len(got); start += width {
				bank.unpacked(got, x, start, min(len(got), start+width))
			}
			if !slices.EqualFunc(got, want, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatalf("rate=%d chunk=%d", rate, width)
			}
		}
	}
}
