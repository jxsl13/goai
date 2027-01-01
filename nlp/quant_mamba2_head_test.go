package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestMamba2HeadMatchesTwoPass(t *testing.T) {
	for _, width := range []int{1, 7, 8, 9, 63, 64, 128} {
		const size = 128
		x := make([]float64, width)
		state := make([]float64, size*width)
		for i := range state {
			state[i] = math.Sin(.17 * float64(i))
		}
		want := slices.Clone(state)
		var b, c [size]float64
		for step := range 5 {
			decay := math.Exp(-.03 * float64(step+1))
			for j := range x {
				x[j] = math.Cos(.07 * float64(j+step))
			}
			for i := range size {
				b[i] = math.Sin(.23 * float64(i+step))
				c[i] = math.Cos(.59 * float64(i-step))
				for j := range width {
					offset := i*width + j
					want[offset] = decay*want[offset] + b[i]*x[j]
				}
			}
			got := make([]float64, width)
			updateMambaHead(got, state, x, b[:], c[:], decay)
			if !slices.Equal(state, want) {
				t.Fatalf("width %d step %d changed state", width, step)
			}
			for j, v := range got {
				var sum float64
				for i := range size {
					sum += c[i] * want[i*width+j]
				}
				if v != sum {
					t.Fatalf("width %d step %d channel %d got %g want %g", width, step, j, v, sum)
				}
			}
		}
	}
}

func BenchmarkMamba2HeadUpdate(b *testing.B) {
	const width, size = 64, 128
	var x [width]float64
	var input, readout [size]float64
	for i := range x {
		x[i] = math.Cos(.07 * float64(i))
	}
	for i := range size {
		input[i] = math.Sin(.23 * float64(i))
		readout[i] = math.Cos(.59 * float64(i))
	}
	for _, name := range []string{"two-pass", "fused"} {
		b.Run(name, func(b *testing.B) {
			state := make([]float64, width*size)
			result := make([]float64, width)
			for b.Loop() {
				clear(result)
				if name == "fused" {
					updateMambaHead(result, state, x[:], input[:], readout[:], .95)
					continue
				}
				for i, bi := range input {
					row := state[i*width:][:width]
					for j, v := range row {
						row[j] = .95*v + bi*x[j]
					}
				}
				for j := range width {
					var sum float64
					for i, ci := range readout {
						sum += ci * state[i*width+j]
					}
					result[j] = sum
				}
			}
		})
	}
}
