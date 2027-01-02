package realfft

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// A separately prepared scalar stage retains the unpacked rotations,
// including those replaced with packed rotations in a native plan.
func TestImageStages(t *testing.T) {
	rng := rand.New(rand.NewPCG(62, 19))
	for _, n := range []int{2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 18, 24, 25, 27, 28, 30, 32, 49, 81, 125, 150, 243, 250, 375, 625, 56, 84, 112, 196, 224, 448, 784, 45, 48, 60, 64, 75, 80, 96, 120, 128, 135, 160, 192, 225, 240, 480, 525, 640, 720, 1024} {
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
				s.two(got, src, false)
				ref.scalarTwo(want, src)
			case 3:
				s.three(got, src)
				ref.scalarThree(want, src)
			case 4:
				s.four(got, src, false, false)
				ref.scalarFour(want, src)
			case 5:
				s.five(got, src)
				ref.scalarFive(want, src)
			case 7:
				s.seven(got, src)
				ref.scalarSeven(want, src)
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

// Compare direct input conversion with the original two-pass operation.
// Include quarter lengths of one, unaligned rows and larger powers of two.
func TestFusedFirstRow(t *testing.T) {
	rng := rand.New(rand.NewPCG(62, 20))
	for _, w := range []int{8, 16, 24, 40, 56, 64, 72, 224, 512, 1280} {
		data := make([]float32, w+1)[1:]
		wide := make([]float64, w+1)[1:]
		want := make([]complex128, w/2)
		src := make([]complex128, w/2)
		for i := range data {
			data[i] = float32(rng.NormFloat64())
			wide[i] = float64(data[i])
		}
		for i := range src {
			src[i] = complex(wide[2*i], wide[2*i+1])
		}
		cpuPlan(w / 2).stages[0].scalarFour(want, src)
		got := make([]complex128, w/2+2)
		got[0], got[len(got)-1] = 7, 9
		startRow(got[1:len(got)-1], data)
		if !slices.Equal(got[1:len(got)-1], want) {
			t.Fatalf("float32 row width %d", w)
		}
		clear(got[1 : len(got)-1])
		startRow(got[1:len(got)-1], wide)
		if !slices.Equal(got[1:len(got)-1], want) || got[0] != 7 || got[len(got)-1] != 9 {
			t.Fatalf("float64 row width %d", w)
		}
	}
}

func TestFusedColumnEdges(t *testing.T) {
	for _, h := range []int{64, 72, 75, 112, 224} {
		for _, w := range []int{62, 64, 66, 68} {
			for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
				f, i := (imageCase{"edge", 2, h, w, dt}).inputs(t)
				for _, norm := range []backend.FFTNorm{backend.FFTOrtho, backend.FFTForward, backend.FFTBackward} {
					f.Norm, i.Norm = norm, norm
					checkFusedColumns(t, f)
					checkFusedColumns(t, i)
				}
			}
		}
	}
}

// Force the transposed reference layout for comparison with blocked
// gathers and stores in both directions and all normalization modes.
func checkFusedColumns(t *testing.T, g Geometry) {
	t.Helper()
	h, w, dt := g.Height, g.Width, g.Input.Dtype()
	rows := cpuPlan(w / 2)
	plan := imagePlan{rows: rows, cols: cpuPlan(h), pitch: h, rotations: rows.rotations}
	temp := make([]complex128, g.Planes*h*(w/2+1))
	got := Transform(tensor.CPU(), g, true)
	match := false
	if dt == tensor.F32 {
		want := make([]float32, g.Output.Numel())
		transformBatch(g, g.Input.Storage().F32(), want, temp, plan, false)
		match = slices.Equal(got.Storage().F32(), want)
	} else {
		want := make([]float64, g.Output.Numel())
		transformBatch(g, g.Input.Storage().F64(), want, temp, plan, false)
		match = slices.Equal(got.Storage().F64(), want)
	}
	if !match {
		t.Fatalf("%dx%d dtype=%v inverse=%v norm=%v", h, w, dt, g.Inverse, g.Norm)
	}
}

// Compare grouped float64 columns with separate transforms for every
// packed-width residue. Include multiple planes and both directions.
func TestFloat64ColumnGroups(t *testing.T) {
	for _, h := range []int{81, 125, 135, 150, 256} {
		for _, w := range []int{126, 129, 130, 133} {
			c := imageCase{"columns", 2, h, w, tensor.F64}
			f, inv := c.inputs(t)
			for _, g := range []Geometry{f, inv} {
				g.Norm = backend.FFTOrtho
				src := g.Input.Storage().F64()
				saved := slices.Clone(src)
				want := make([]float64, g.Output.Numel())
				plan := imagePlan{cols: cpuPlan(h), rows: cpuPlan(w), pitch: h}
				if w%2 == 0 {
					plan.rows = cpuPlan(w / 2)
					plan.rotations = plan.rows.rotations
				}
				tmp := make([]complex128, g.Planes*h*(w/2+1))
				transformBatch(g, src, want, tmp, plan, false)
				guard := make([]float64, len(want)+2)
				guard[0], guard[len(guard)-1] = 7, 9
				transform(g, src, guard[1:len(guard)-1], true)
				if guard[0] != 7 || guard[len(guard)-1] != 9 || !slices.Equal(saved, src) || !slices.Equal(guard[1:len(guard)-1], want) {
					t.Fatalf("grouped columns h=%d w=%d inverse=%v", h, w, g.Inverse)
				}
			}
		}
	}
}
