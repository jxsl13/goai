package realfft

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// A separately prepared scalar stage retains the unpacked rotations,
// including those replaced with packed rotations in a native plan.
func TestImageStages(t *testing.T) {
	rng := rand.New(rand.NewPCG(62, 19))
	for _, n := range []int{4, 5, 8, 12, 15, 16, 24, 25, 32, 45, 48, 60, 64, 75, 80, 96, 120, 128, 135, 160, 192, 225, 240, 480, 525, 640, 720, 1024} {
		plan := newCPUAxis(n)
		src, got, want := make([]complex128, n), make([]complex128, n), make([]complex128, n)
		for i := range src {
			src[i] = complex(rng.NormFloat64(), rng.NormFloat64())
		}
		for _, s := range plan.stages {
			ref := fftStage{radix: s.radix, width: s.width, roots: make([]complex128, s.width*(s.radix-1))}
			for j := 1; j < s.radix; j++ {
				for k := range s.width {
					ref.roots[(j-1)*s.width+k] = phase(-2 * math.Pi * float64(j*k) / float64(s.radix*s.width))
				}
			}
			switch s.radix {
			case 2:
				s.two(got, src)
				ref.scalarTwo(want, src)
			case 3:
				s.three(got, src)
				ref.scalarThree(want, src)
			case 4:
				s.four(got, src)
				ref.scalarFour(want, src)
			case 5:
				s.five(got, src)
				ref.scalarFive(want, src)
			default:
				continue
			}
			for i, z := range got {
				if !(cmplx.Abs(z-want[i]) <= 1e-14) {
					t.Fatalf("n=%d radix=%d width=%d index=%d got %v want %v", n, s.radix, s.width, i, z, want[i])
				}
			}
		}
	}
}

// Force both layouts for all four residues of the packed width, including
// the last partial group in one plane immediately before the next plane.
func TestColumnGroups(t *testing.T) {
	for _, w := range []int{254, 257, 258, 261} {
		t.Run(fmt.Sprint(w), func(t *testing.T) {
			t.Parallel()
			c := imageCase{"tail", 2, 256, w, tensor.F32}
			f, i := c.inputs(t)
			for _, g := range []Geometry{f, i} {
				input := g.Input.Storage().F32()
				want := make([]float32, g.Output.Numel())
				plan := imagePlan{cols: cpuPlan(g.Height), rows: cpuPlan(w), pitch: g.Height}
				if w%2 == 0 {
					plan.rows = cpuPlan(w / 2)
					plan.rotations = plan.rows.rotations
				}
				tmp := make([]complex128, g.Planes*g.Height*(w/2+1))
				transformBatch(g, input, want, tmp, plan, false)
				got := Transform(tensor.CPU(), g, true).Storage().F32()
				if !slices.Equal(got, want) {
					t.Fatalf("layout mismatch inverse=%v", g.Inverse)
				}
			}
		})
	}
}

func TestPlanePartitions(t *testing.T) {
	for _, c := range []imageCase{{"tiny", 17, 28, 28, tensor.F32}, {"padded", 7, 128, 64, tensor.F64}, {"odd", 9, 29, 43, tensor.F64}, {"row", 53, 1, 400, tensor.F32}} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			f, i := c.inputs(t)
			for _, g := range []Geometry{f, i} {
				want := Transform(tensor.CPU(), g, false).Cast(tensor.F64).Storage().F64()
				for range 3 {
					got := Transform(tensor.CPU(), g, true).Cast(tensor.F64).Storage().F64()
					if !slices.Equal(got, want) {
						t.Fatalf("batch mismatch inverse=%v", g.Inverse)
					}
				}
			}
		})
	}
}
