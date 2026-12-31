//go:build goexperiment.simd

package nlp

import (
	"math"
	"slices"
	"testing"
)

func TestMamba2ScanChannels(t *testing.T) {
	const decay = 0.9573
	for _, width := range []int{1, 7, 8, 15, 16, 63, 64, 128} {
		for _, n := range []int{1, 17, 128} {
			x, b, c := make([]float64, width), make([]float64, n), make([]float64, n)
			for i := range x {
				x[i] = math.Cos(float64(i) * .27)
			}
			for i := range b {
				b[i] = math.Sin(float64(i) * .38)
				c[i] = math.Cos(float64(i) * .57)
			}
			state := make([]float64, width*n)
			for i := range state {
				state[i] = math.Sin(float64(i) * .163)
			}
			want := slices.Clone(state)
			for step := range 3 {
				got, readout := make([]float64, width), make([]float64, width)
				end := scanMambaChannels(got, state, x, b, c, decay)
				if end != width&^7 {
					t.Fatalf("width %d covered %d", width, end)
				}
				for i := range n {
					for j := range end {
						k := i*width + j
						want[k] = math.FMA(b[i], x[j], float64(decay*want[k]))
						readout[j] = math.FMA(c[i], want[k], readout[j])
					}
				}
				if !slices.Equal(state, want) || !slices.Equal(got, readout) {
					t.Fatalf("width %d states %d step %d changed state or readout", width, n, step)
				}
			}
		}
	}
}
